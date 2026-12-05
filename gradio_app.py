"""
Captionz — Gradio UI (built for Hugging Face Spaces, also runs locally).

    python gradio_app.py [--backend ollama|hf] [--share]

Presentation layer only: every decision (prompt composition, backend, caption
policy, files) lives in captionz_core.py / captionz_hf.py. On Spaces the
backend defaults to "hf" (transformers, ZeroGPU); locally to "ollama".

Sources: upload (files or a folder), or paste an image into the paste box.
Uploaded files are copied to a work folder; captions are written next to them
and offered as a zip.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import gradio as gr

from captionz_core import (
    BACKENDS, CAPTION_LENGTHS, CAPTION_TYPES, DEFAULT_OLLAMA_URL, DEFAULT_OPENAI_URL, EXTRA_OPTIONS,
    IMAGE_EXTS, BatchProgress, Job, Settings, active_model, build_prompt, make_backend, run_jobs, save_pasted_image,
)
from captionz_llamacpp import DEFAULT_DIR as LC_DIR, DEFAULT_MODEL as LC_DEFAULT, KNOWN_MODELS as LC_KNOWN, \
    ModelRegistry, ServerBinary, set_language as lc_set_language
from i18n import backend_labels, language_options, normalize, status_label, t

ON_SPACES = bool(os.environ.get("SPACE_ID"))
DEFAULT_BACKEND = os.environ.get("CAPTIONZ_BACKEND", "hf" if ON_SPACES else "ollama")
WORK_DIR = Path(tempfile.gettempdir()) / "captionz_gradio"
_backend_cache: dict[str, object] = {}

# UI language: CAPTIONZ_LANG (handy on Spaces, where settings.json is not kept),
# otherwise the `language` setting
LANG = normalize(os.environ.get("CAPTIONZ_LANG") or Settings.load().language)
lc_set_language(LANG)


# --------------------------------------------------------------------------- #
# Glue (thin): settings from widgets, backend cache, file handling
# --------------------------------------------------------------------------- #
def settings_from_ui(backend, url, model, hf_model, ctype, length, options, name, custom,
                      prefix, suffix, single, temperature, max_side, max_tokens=1024, no_think=True,
                      lc_model="", oa_url="", oa_key="", oa_model="", lang=LANG) -> Settings:
    s = Settings.load()
    s.language = lang or s.language
    s.backend, s.ollama_url, s.model, s.hf_model = backend, url or DEFAULT_OLLAMA_URL, model or "", hf_model or ""
    s.llamacpp_model = lc_model or ""
    _openai_from_ui(s, oa_url, oa_key, oa_model)
    s.caption_type, s.caption_length, s.options = ctype, length, list(options or [])
    s.name, s.custom_prompt = name or "", custom or ""
    s.prefix, s.suffix, s.single_line = prefix or "", suffix or "", bool(single)
    s.temperature, s.max_side, s.max_tokens = float(temperature), int(max_side), int(max_tokens or 0)
    s.no_think = bool(no_think)
    s.existing, s.extension = "overwrite", ".txt"   # Spaces: temp copies, always overwrite
    return s.normalized()


def _openai_from_ui(s: Settings, oa_url, oa_key, oa_model="") -> None:
    """The key box starts empty (the page may be shared): empty = the key of settings.json."""
    s.openai_url = (oa_url or "").strip() or s.openai_url or DEFAULT_OPENAI_URL
    s.openai_key = (oa_key or "").strip() or s.openai_key
    s.openai_model = oa_model or ""


def get_backend(s: Settings):
    key = (f"{s.backend}|{s.ollama_url}|{s.hf_model}|{s.llamacpp_model}|{s.max_tokens}|{s.no_think}"
           f"|{s.openai_url}|{s.openai_key}")
    if key not in _backend_cache:
        _backend_cache.clear()
        _backend_cache[key] = make_backend(s)
    return _backend_cache[key]


def lc_registry() -> ModelRegistry:
    s = Settings.load()
    return ModelRegistry(Path(s.llamacpp_dir) if s.llamacpp_dir else LC_DIR)


def list_models(backend, url, hf_model, lc_model, oa_url="", oa_key=""):
    s = Settings.load()
    s.backend, s.ollama_url, s.hf_model, s.llamacpp_model = backend, url or DEFAULT_OLLAMA_URL, hf_model or "", lc_model or ""
    _openai_from_ui(s, oa_url, oa_key)
    try:
        models = get_backend(s).list_models()
        status = t(LANG, "vision_count", n=len(models))
        if backend == "llamacpp" and not lc_registry().list():
            status = t(LANG, "lc_default_note")
    except Exception as e:  # noqa: BLE001
        models, status = [], f"{t(LANG, 'error_short')} {e}"
    upd = gr.update(choices=models, value=models[0] if models else None)
    return (upd if backend == "ollama" else gr.update(), upd if backend == "hf" else gr.update(),
            upd if backend == "llamacpp" else gr.update(), upd if backend == "openai" else gr.update(), status)


def lc_action(kind, arg, progress=gr.Progress()):
    """Model management for the llama.cpp backend (runs in the request thread)."""
    reg = lc_registry()
    lines = []
    def lg(m):
        lines.append(m)
        progress(0, desc=m)
    try:
        if kind == "download":
            reg.add_known(arg or LC_DEFAULT["name"], lg)
        elif kind == "import":
            if not arg:
                raise ValueError(t(LANG, "pick_ollama_model"))
            reg.import_from_ollama(arg, None, lg)
        elif kind == "update-server":
            ServerBinary(reg.models_dir.parent, Settings.load().llamacpp_build).update(lg)
        lines.append(t(LANG, "task_done"))
    except Exception as e:  # noqa: BLE001
        lines.append(f"✖ {e}")
    models = reg.list() or [LC_DEFAULT["name"]]
    return gr.update(choices=models, value=models[0]), "\n".join(lines[-12:])


def preview_prompt(ctype, length, options, name, custom):
    return build_prompt(ctype, length, list(options or []), name or "", custom or "")


def import_files(files, items):
    """Copy uploaded files into the work folder and append them to the list."""
    items = list(items or [])
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    known = {it["path"] for it in items}
    added = 0
    for f in files or []:
        src = Path(f if isinstance(f, str) else getattr(f, "name", str(f)))
        if src.suffix.lower() not in IMAGE_EXTS:
            continue
        dst = WORK_DIR / src.name
        n = 1
        while dst.exists() and str(dst) not in known:
            dst = WORK_DIR / f"{src.stem}_{n}{src.suffix}"
            n += 1
        if str(dst) in known:
            continue
        shutil.copy(src, dst)
        items.append({"path": str(dst), "caption": "", "status": "en attente", "seconds": 0.0})
        added += 1
    return items, *render(items), t(LANG, "added_log", n=added)


def import_pasted(img, items):
    if img is None:
        return items, *render(items), t(LANG, "no_pasted")
    items = list(items or [])
    out = save_pasted_image(img, WORK_DIR)
    items.append({"path": str(out), "caption": "", "status": "en attente", "seconds": 0.0})
    return items, *render(items), t(LANG, "pasted_log", name=out.name)


def clear_items():
    return [], *render([]), t(LANG, "cleared")


def render(items):
    """Gallery + table views of the item list."""
    gallery = [(it["path"], Path(it["path"]).name) for it in items]
    table = [[Path(it["path"]).name, status_label(LANG, it["status"]),
              f"{it['seconds']:.1f}s" if it["seconds"] else "", it["caption"]] for it in items]
    return gallery, table


def make_zip(items) -> str | None:
    done = [it for it in items if it["caption"]]
    if not done:
        return None
    zpath = WORK_DIR / f"captions_{time.strftime('%Y%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for it in done:
            p = Path(it["path"])
            z.writestr(p.with_suffix(".txt").name, it["caption"] + "\n")
    return str(zpath)


def run_all(items, backend, url, model, hf_model, ctype, length, options, name, custom,
             prefix, suffix, single, temperature, max_side, max_tokens, no_think, lc_model,
             oa_url="", oa_key="", oa_model="", lang=LANG, progress=gr.Progress()):
    items = list(items or [])
    if not items:
        yield items, *render(items), None, t(LANG, "add_images_first")
        return
    s = settings_from_ui(backend, url, model, hf_model, ctype, length, options, name, custom,
                         prefix, suffix, single, temperature, max_side, max_tokens, no_think, lc_model,
                         oa_url, oa_key, oa_model, lang)
    try:
        be = get_backend(s)
        if s.backend == "ollama" and not s.model:
            s.model = be.list_models()[0]
        if s.backend == "openai" and not s.openai_model:
            s.openai_model = be.list_models()[0]
    except Exception as e:  # noqa: BLE001
        yield items, *render(items), None, t(LANG, "backend_unavailable", e=e)
        return
    log = [t(LANG, "start_log_gradio", n=len(items), backend=s.backend,
             model=active_model(s) or t(LANG, "default_model"))]
    jobs = [Job(Path(it["path"])) for it in items]
    prog = BatchProgress(lang)
    for ev in run_jobs(jobs, None, s, force=True, backend=be, progress=prog, log=log.append):
        if ev[0] == "progress":     # ("progress", done, total): nothing to render beyond the bar
            continue
        idx = ev[1]
        job, it = jobs[idx], items[idx]
        snap = prog.snapshot()
        progress(snap["fraction"], desc=snap["text"])
        if ev[0] == "phase" and ev[2] == "chargement":
            log.append(t(LANG, "loading_model_log", model=prog.model))
        if ev[0] == "row":
            it.update(status=job.status, caption=job.caption, seconds=job.duration)
            if job.status in ("ok", "erreur"):
                log.append(t(LANG, "row_log_gradio", mark="✔" if job.status == "ok" else "✖",
                             name=job.path.name, secs=f"{job.duration:.1f}",
                             detail=job.error or job.caption[:80]))
        yield items, *render(items), None, "\n".join(log + [snap["text"]])
    ok = sum(it["status"] == "ok" for it in items)
    log.append(t(LANG, "done_log_gradio", ok=ok, n=len(items), snap=prog.snapshot()["text"]))
    yield items, *render(items), make_zip(items), "\n".join(log)


def on_select(items, evt: gr.SelectData):
    idx = evt.index if isinstance(evt.index, int) else evt.index[0]
    if not items or idx is None or idx >= len(items):
        return idx, ""
    return idx, items[idx]["caption"]


def save_caption(items, idx, text):
    items = list(items or [])
    if idx is None or idx >= len(items):
        return items, *render(items), None, t(LANG, "select_in_gallery")
    items[idx]["caption"] = (text or "").strip()
    if items[idx]["status"] != "erreur":
        items[idx]["status"] = "ok"
    Path(items[idx]["path"]).with_suffix(".txt").write_text(items[idx]["caption"] + "\n", "utf-8")
    return items, *render(items), make_zip(items), t(LANG, "caption_saved_for", name=Path(items[idx]["path"]).name)


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def build(default_backend: str = DEFAULT_BACKEND) -> gr.Blocks:
    s0 = Settings.load()
    BL = backend_labels(LANG)
    with gr.Blocks(title="Captionz") as demo:
        gr.Markdown(t(LANG, "app_title_md"))
        items = gr.State([])
        sel_idx = gr.State(None)

        with gr.Row():
            with gr.Column(scale=3):
                with gr.Group():
                    with gr.Row():
                        backend = gr.Dropdown([(BL[b], b) for b in BACKENDS], value=default_backend,
                                              label=t(LANG, "backend"), scale=1)
                        url = gr.Textbox(value=s0.ollama_url, label=t(LANG, "url_ollama"), scale=2,
                                         visible=default_backend == "ollama")
                        model = gr.Dropdown([], value=None, label=t(LANG, "model_ollama"), scale=3,
                                             visible=default_backend == "ollama", allow_custom_value=True)
                        hf_model = gr.Dropdown([], value=None, label=t(LANG, "model_transformers"), scale=3,
                                                visible=default_backend == "hf", allow_custom_value=True)
                        lc_model = gr.Dropdown([], value=None, label=t(LANG, "model_llamacpp"), scale=3,
                                                visible=default_backend == "llamacpp", allow_custom_value=True)
                        oa_url = gr.Textbox(value=s0.openai_url, label=t(LANG, "url_openai"), scale=2,
                                             visible=default_backend == "openai")
                        oa_key = gr.Textbox(value="", label=t(LANG, "api_key"), type="password", scale=2,
                                            placeholder=t(LANG, "api_key_placeholder"),
                                            visible=default_backend == "openai")
                        oa_model = gr.Dropdown([], value=None, label=t(LANG, "model_openai"), scale=3,
                                                visible=default_backend == "openai", allow_custom_value=True)
                        refresh = gr.Button("↻", scale=0, min_width=48)
                    status = gr.Markdown("…")
                    with gr.Row():
                        lang = gr.Dropdown([(name, code) for code, name in language_options(LANG).items()],
                                           value=LANG, label=t(LANG, "ui_language"), scale=1)
                        lang_note = gr.Markdown("")
                    with gr.Accordion(t(LANG, "lc_manager_title"), open=False, visible=default_backend == "llamacpp") as lc_box:
                        with gr.Row():
                            lc_known = gr.Dropdown(list(LC_KNOWN), value=LC_DEFAULT["name"], label=t(LANG, "download_hf"))
                            lc_dl = gr.Button(t(LANG, "download"))
                        with gr.Row():
                            try:
                                _oll = lc_registry().ollama_vision_models()
                            except Exception:
                                _oll = []
                            lc_oll = gr.Dropdown(_oll, value=_oll[0] if _oll else None, label=t(LANG, "import_from_ollama"),
                                                  allow_custom_value=True)
                            lc_imp = gr.Button(t(LANG, "import"))
                            lc_srv = gr.Button(t(LANG, "update_server"))
                        lc_log = gr.Textbox(lines=3, label=t(LANG, "models_log"), interactive=False)

                with gr.Group():
                    gr.Markdown(t(LANG, "sources_md"))
                    files = gr.File(file_count="multiple", type="filepath", label=t(LANG, "files_label"),
                                    file_types=["image"], height=120)
                    with gr.Row():
                        paste = gr.Image(type="pil", sources=["clipboard", "upload"], label=t(LANG, "paste_label"),
                                          height=160)
                        with gr.Column():
                            add_paste = gr.Button(t(LANG, "add_pasted"))
                            clear = gr.Button(t(LANG, "clear_list"), variant="secondary")

                with gr.Group():
                    gr.Markdown("**" + t(LANG, "prompt") + "**")
                    with gr.Row():
                        ctype = gr.Dropdown(list(CAPTION_TYPES), value=s0.caption_type, label=t(LANG, "caption_type"), scale=2)
                        length = gr.Dropdown(list(CAPTION_LENGTHS), value=s0.caption_length, label=t(LANG, "length"), scale=1)
                    with gr.Accordion(t(LANG, "extra_options"), open=False):
                        options = gr.CheckboxGroup(EXTRA_OPTIONS, value=[o for o in s0.options if o in EXTRA_OPTIONS],
                                                    label="", show_label=False)
                    name = gr.Textbox(value=s0.name, label=t(LANG, "char_name"),
                                       placeholder=t(LANG, "name_empty_hint"))
                    custom = gr.Textbox(value=s0.custom_prompt, lines=2, label=t(LANG, "custom_prompt"))
                    final_prompt = gr.Textbox(lines=3, interactive=False, label=t(LANG, "final_prompt"))

                with gr.Group():
                    gr.Markdown(t(LANG, "output_md"))
                    with gr.Row():
                        prefix = gr.Textbox(value=s0.prefix, label=t(LANG, "prefix"))
                        suffix = gr.Textbox(value=s0.suffix, label=t(LANG, "suffix"))
                        single = gr.Checkbox(value=s0.single_line, label=t(LANG, "single_line"))
                    with gr.Row():
                        temperature = gr.Slider(0, 1.5, value=s0.temperature, step=0.1, label=t(LANG, "temperature"))
                        max_side = gr.Number(value=s0.max_side, precision=0, label=t(LANG, "max_side"))
                        max_tokens = gr.Number(value=s0.max_tokens, precision=0, label=t(LANG, "max_tokens"))
                        no_think = gr.Checkbox(value=s0.no_think, label=t(LANG, "no_think"))

                run = gr.Button("▶ " + t(LANG, "caption_all"), variant="primary")
                log = gr.Textbox(lines=6, label=t(LANG, "log_label"), interactive=False)

            with gr.Column(scale=2):
                gallery = gr.Gallery(label=t(LANG, "images"), columns=3, height=320, allow_preview=True, type="filepath")
                table = gr.Dataframe(headers=[t(LANG, "col_file"), t(LANG, "col_status"), t(LANG, "col_time"),
                                              t(LANG, "col_caption")], type="array",
                                     interactive=False, wrap=True, label=t(LANG, "results"))
                caption_box = gr.Textbox(lines=6, label=t(LANG, "caption_editable"))
                save = gr.Button(t(LANG, "save_caption_btn"))
                zip_out = gr.File(label=t(LANG, "zip_download"), interactive=False)

        # ---- wiring ---------------------------------------------------------- #
        def on_language(code):
            global LANG
            s = Settings.load()
            s.language = code
            s.save()
            LANG = code            # dynamic labels follow immediately; the built page needs a restart
            return t(code, "lang_restart_note")
        lang.change(on_language, lang, lang_note)

        prompt_inputs = [ctype, length, options, name, custom]
        for w in prompt_inputs:
            w.change(preview_prompt, prompt_inputs, final_prompt)
        demo.load(preview_prompt, prompt_inputs, final_prompt)

        def on_backend(b):
            return (gr.update(visible=b == "ollama"), gr.update(visible=b == "ollama"), gr.update(visible=b == "hf"),
                    gr.update(visible=b == "llamacpp"), gr.update(visible=b == "llamacpp"),
                    gr.update(visible=b == "openai"), gr.update(visible=b == "openai"), gr.update(visible=b == "openai"))
        lm_in, lm_out = [backend, url, hf_model, lc_model, oa_url, oa_key], [model, hf_model, lc_model, oa_model, status]
        backend.change(on_backend, backend, [url, model, hf_model, lc_model, lc_box, oa_url, oa_key, oa_model]) \
               .then(list_models, lm_in, lm_out)
        refresh.click(list_models, lm_in, lm_out)
        demo.load(list_models, lm_in, lm_out)
        lc_dl.click(lambda k: lc_action("download", k), lc_known, [lc_model, lc_log])
        lc_imp.click(lambda o: lc_action("import", o), lc_oll, [lc_model, lc_log])
        lc_srv.click(lambda: lc_action("update-server", ""), None, [lc_model, lc_log])

        files.upload(import_files, [files, items], [items, gallery, table, log])
        add_paste.click(import_pasted, [paste, items], [items, gallery, table, log])
        clear.click(clear_items, None, [items, gallery, table, log])
        gallery.select(on_select, items, [sel_idx, caption_box])
        save.click(save_caption, [items, sel_idx, caption_box], [items, gallery, table, zip_out, log])
        run.click(run_all, [items, backend, url, model, hf_model, ctype, length, options, name, custom,
                            prefix, suffix, single, temperature, max_side, max_tokens, no_think, lc_model,
                            oa_url, oa_key, oa_model, lang],
                  [items, gallery, table, zip_out, log])
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=BACKENDS, default=DEFAULT_BACKEND)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    build(a.backend).launch(server_name=a.host, server_port=a.port, share=a.share, inbrowser=not a.no_browser)


if __name__ == "__main__":
    main()
