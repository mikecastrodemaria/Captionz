"""
Captionz — NiceGUI web UI (same core as the Tkinter app).

    python app.py --ui web [--port 8080] [--host 0.0.0.0] [--no-browser]
    python webui.py            # direct launch

Single-user local tool: state lives at module level (settings, jobs, captioner).
Sources: a local path (file or folder), browser upload, or paste (Ctrl+V) of an
image or screenshot into the page.
"""

from __future__ import annotations

import asyncio
import base64
import io
import queue
import time
from pathlib import Path

from nicegui import run, ui

from captionz_core import (
    APP_TITLE, BACKENDS, CAPTION_LENGTHS, CAPTION_TYPES, DEFAULT_OLLAMA_URL, DEFAULT_OPENAI_URL,
    EXTRA_OPTIONS, IMAGE_EXTS, Captioner, Job, OllamaClient, OpenAIBackend, Settings, active_model, collect_images, save_pasted_image,
)
from captionz_llamacpp import DEFAULT_DIR as LC_DIR, DEFAULT_MODEL as LC_DEFAULT, KNOWN_MODELS as LC_KNOWN, \
    ModelRegistry, ServerBinary, set_language as lc_set_language
from i18n import backend_labels, language_options, status_label, t

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

STATUS_COLOR = {"ok": "text-green-7", "erreur": "text-red-7", "ignoré": "text-amber-8", "en cours": "text-blue-7"}

# ---- module state (single user) -------------------------------------------- #
settings = Settings.load()
LANG = settings.language                    # UI language, refreshed by build() on language change
BL = backend_labels(LANG)                   # localized backend labels
lc_set_language(LANG)
jobs: list[Job] = []
captioner = Captioner()
W: dict[str, object] = {}   # widgets
MODELS_BY_BACKEND: dict[str, str] = {"ollama": settings.model, "llamacpp": settings.llamacpp_model,
                                     "openai": settings.openai_model, "hf": settings.hf_model}


def lc_registry() -> ModelRegistry:
    return ModelRegistry(Path(settings.llamacpp_dir) if settings.llamacpp_dir else LC_DIR)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    W["log"].push(time.strftime("[%H:%M:%S] ") + msg)


def collect_settings() -> Settings:
    s = Settings(
        backend=W["backend"].value,
        ollama_url=(W["url"].value or "").strip() or DEFAULT_OLLAMA_URL,
        model=MODELS_BY_BACKEND.get("ollama", ""),
        openai_url=(W["oa_url"].value or "").strip() or DEFAULT_OPENAI_URL,
        openai_key=(W["oa_key"].value or "").strip(),
        openai_model=MODELS_BY_BACKEND.get("openai", ""),
        llamacpp_model=MODELS_BY_BACKEND.get("llamacpp", ""),
        hf_model=MODELS_BY_BACKEND.get("hf", ""),
        llamacpp_dir=settings.llamacpp_dir,
        llamacpp_build=settings.llamacpp_build,
        caption_type=W["type"].value,
        caption_length=W["length"].value,
        options=[o for o, cb in W["opts"] if cb.value],
        name=W["name"].value or "",
        custom_prompt=(W["custom"].value or "").strip(),
        prefix=W["prefix"].value or "",
        suffix=W["suffix"].value or "",
        extension=(W["ext"].value or "").strip() or ".txt",
        recursive=W["recursive"].value,
        existing=W["existing"].value,
        temperature=float(W["temp"].value or 0),
        max_tokens=int(W["maxtok"].value or 0),
        no_think=W["nothink"].value,
        single_line=W["single"].value,
        keep_alive=str(W["keep"].value or "0"),
        max_side=int(W["maxside"].value or 0),
        cpu_only=W["cpu"].value,
        dark=bool(W["dark"].value),
        language=settings.language,
        paste_dir=settings.paste_dir,
        vision_blocklist=list(settings.vision_blocklist),
    ).normalized()
    return s


def update_prompt_preview(*_) -> None:
    try:
        W["preview"].value = collect_settings().prompt
    except Exception:
        pass


def row_of(idx: int) -> dict:
    j = jobs[idx]
    if j.status == "en cours" and j.started:
        t = f"{time.time() - j.started:.0f}s…"
    else:
        t = f"{j.duration:.1f}s" if j.duration else ""
    return {"id": idx, "file": str(j.path), "name": j.path.name, "status": status_label(LANG, j.status),
            "status_key": j.status, "time": t}


def refresh_table(keep_selection: bool = True) -> None:
    t = W["table"]
    sel = {r["id"] for r in t.selected} if keep_selection else set()
    t.rows = [row_of(i) for i in range(len(jobs))]
    t.selected = [r for r in t.rows if r["id"] in sel]
    t.update()
    W["count"].text = f"{len(jobs)} image{'s' if len(jobs) > 1 else ''}"


def selected_indices() -> list[int]:
    return sorted(r["id"] for r in W["table"].selected)


def current_index() -> int | None:
    sel = selected_indices()
    return sel[0] if sel else None


def thumbnail_data_url(path: Path, max_side: int = 900) -> str | None:
    if Image is None:
        return None
    try:
        img = Image.open(path)
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def show_selected() -> None:
    idx = current_index()
    if idx is None:
        W["image"].set_source("")
        W["caption"].value = ""
        W["capfile"].text = ""
        return
    j = jobs[idx]
    W["image"].set_source(thumbnail_data_url(j.path) or "")
    cap = j.path.with_suffix(collect_settings().extension)
    text = j.caption
    if not text and cap.exists():
        try:
            text = cap.read_text("utf-8").strip()
        except Exception:
            text = ""
    W["caption"].value = text
    W["capfile"].text = cap.name + (" (existe)" if cap.exists() else "")


def add_paths(paths: list[Path]) -> None:
    images = collect_images(paths, W["recursive"].value)
    existing = {j.path for j in jobs}
    added = 0
    for img in images:
        if img not in existing:
            jobs.append(Job(img))
            added += 1
    refresh_table()
    log(t(LANG, "added_log_dup", added=added, dup=len(images) - added))
    if added:
        W["table"].selected = [W["table"].rows[-1]]
        W["table"].update()
        show_selected()


# --------------------------------------------------------------------------- #
# Actions
# --------------------------------------------------------------------------- #
def on_backend_change() -> None:
    b = W["backend"].value
    W["url"].visible = b == "ollama"
    W["oa_url"].visible = W["oa_key"].visible = b == "openai"
    W["btn_models"].visible = b == "llamacpp"
    W["model"].options = [MODELS_BY_BACKEND.get(b)] if MODELS_BY_BACKEND.get(b) else []
    W["model"].value = MODELS_BY_BACKEND.get(b) or None
    W["model"].update()


def on_model_change() -> None:
    if W["model"].value:
        MODELS_BY_BACKEND[W["backend"].value] = W["model"].value


async def refresh_models() -> None:
    b = W["backend"].value
    url = (W["url"].value or "").strip() or DEFAULT_OLLAMA_URL
    W["conn"].text = "…"
    try:
        if b == "ollama":
            models = await run.io_bound(OllamaClient(url, timeout=15).list_vision_models, settings.vision_blocklist)
        elif b == "llamacpp":
            models = lc_registry().list() or [LC_DEFAULT["name"]]
        elif b == "openai":
            models = await run.io_bound(OpenAIBackend((W["oa_url"].value or "").strip(),
                                                      W["oa_key"].value or "").list_models)
        else:
            from captionz_hf import HF_MODELS
            models = list(HF_MODELS)
    except Exception as e:  # noqa: BLE001
        W["conn"].text = t(LANG, "offline") if b in ("ollama", "openai") else t(LANG, "error_short")
        W["model"].options = []
        W["model"].update()
        what = {"ollama": t(LANG, "cannot_reach_ollama"), "openai": t(LANG, "cannot_reach_openai")}.get(
            b, t(LANG, "error_generic"))
        log(t(LANG, "what_log", what=what, e=e))
        return
    W["model"].options = models
    if models:
        if W["model"].value not in models:
            W["model"].value = models[0]
        MODELS_BY_BACKEND[b] = W["model"].value
        if b == "llamacpp":
            have = lc_registry().list()
            W["conn"].text = (t(LANG, "lc_local_count", n=len(have)) if have
                              else t(LANG, "lc_default_note"))
        elif b == "openai":
            W["conn"].text = t(LANG, "openai_choose", n=len(models))
        else:
            W["conn"].text = t(LANG, "vision_count", n=len(models))
    else:
        W["conn"].text = t(LANG, "no_models") if b == "openai" else t(LANG, "no_vision_models")
        if b == "ollama":
            log(t(LANG, "no_vision_found"))
    W["model"].update()


def open_model_manager() -> None:
    reg = lc_registry()
    binary = ServerBinary(reg.models_dir.parent, settings.llamacpp_build)
    with ui.dialog() as dlg, ui.card().classes("w-[760px]"):
        ui.label(t(LANG, "lc_manager_title")).classes("text-lg font-semibold")
        ui.label(t(LANG, "folder_label", path=reg.models_dir)).classes("text-sm opacity-70")
        table = ui.table(columns=[{"name": "name", "label": t(LANG, "model"), "field": "name", "align": "left"},
                                  {"name": "source", "label": t(LANG, "col_source"), "field": "source", "align": "left"},
                                  {"name": "origin", "label": t(LANG, "col_origin"), "field": "origin", "align": "left"}],
                         rows=[], row_key="name", selection="single").classes("w-full").props("dense")

        def fill():
            table.rows = [{"name": m, "source": reg.info(m).get("source", "?"),
                           "origin": reg.info(m).get("repo") or reg.info(m).get("ollama_name") or ""} for m in reg.list()]
            table.update()
            cur = binary.current()
            srv.text = t(LANG, "srv_status", v=cur["tag"] + " " + cur["build"] if cur
                         else t(LANG, "not_installed"))

        async def act(label, fn):
            log(t(LANG, "act_start", label=label))
            try:
                await run.io_bound(fn, log)
                log(t(LANG, "act_done", label=label))
            except Exception as e:  # noqa: BLE001
                log(t(LANG, "act_fail", label=label, e=e))
            fill()
            await refresh_models()

        with ui.row().classes("w-full items-end gap-2"):
            known = ui.select(list(LC_KNOWN), value=LC_DEFAULT["name"], label=t(LANG, "download_hf")).classes("w-80")
            ui.button(t(LANG, "download"), icon="download", on_click=lambda: act(t(LANG, "act_download", name=known.value),
                                                                                lambda lg: reg.add_known(known.value, lg)))
        with ui.row().classes("w-full items-end gap-2"):
            try:
                oll = reg.ollama_vision_models()
            except Exception:
                oll = []
            sel_oll = ui.select(oll, value=oll[0] if oll else None, label=t(LANG, "import_from_ollama")).classes("w-96")
            ui.button(t(LANG, "import"), icon="input", on_click=lambda: sel_oll.value and act(
                t(LANG, "act_import", name=sel_oll.value), lambda lg: reg.import_from_ollama(sel_oll.value, None, lg)))
        with ui.row().classes("w-full items-center gap-2"):
            def selected():
                return table.selected[0]["name"] if table.selected else ""
            def use():
                if selected():
                    MODELS_BY_BACKEND["llamacpp"] = selected()
                    W["model"].value = selected()
                    W["model"].update()
                    dlg.close()
            ui.button(t(LANG, "use"), icon="check", on_click=use)
            ui.button(t(LANG, "update"), icon="sync", on_click=lambda: selected() and act(
                t(LANG, "act_update", name=selected()), lambda lg: reg.update_from_source(selected(), lg))).props("flat")
            ui.button(t(LANG, "delete"), icon="delete", on_click=lambda: selected() and (reg.remove(selected()), fill())).props("flat")
            ui.space()
            srv = ui.label("").classes("text-sm")
            ui.button(t(LANG, "update_server"), icon="system_update_alt",
                      on_click=lambda: act(t(LANG, "act_update_server"), lambda lg: binary.update(lg))).props("flat")
        ui.label(t(LANG, "downloads_in_log")).classes("text-xs opacity-70")
        fill()
    dlg.open()


def add_path_from_input() -> None:
    raw = (W["path"].value or "").strip().strip('"')
    if not raw:
        ui.notify(t(LANG, "path_required"), type="warning")
        return
    p = Path(raw)
    if not p.exists():
        ui.notify(t(LANG, "not_found", p=p), type="negative")
        return
    add_paths([p])
    W["path"].value = ""


async def on_upload(e) -> None:
    data = await e.file.read()
    out_dir = settings.paste_path / "uploads"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(e.file.name).name
    out = out_dir / name
    n = 1
    while out.exists():
        out = out_dir / f"{Path(name).stem}_{n}{Path(name).suffix}"
        n += 1
    out.write_bytes(data)
    if out.suffix.lower() in IMAGE_EXTS:
        add_paths([out])
    else:
        log(t(LANG, "ignored_not_image", name=name))


def on_paste(e) -> None:
    """Image pasted into the page (JS listener below sends a data URL)."""
    args = e.args if isinstance(e.args, dict) else (e.args[0] if e.args else {})
    data_url = args.get("data", "")
    if not data_url.startswith("data:image") or Image is None:
        log(t(LANG, "no_clipboard_image"))
        return
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))
    out = save_pasted_image(img, settings.paste_path)
    log(t(LANG, "pasted_saved", out=out))
    add_paths([out])


def remove_selected() -> None:
    if captioner.is_running():
        return
    sel = set(selected_indices())
    if not sel:
        return
    jobs[:] = [j for i, j in enumerate(jobs) if i not in sel]
    refresh_table(keep_selection=False)
    show_selected()


def clear_jobs() -> None:
    if captioner.is_running():
        return
    jobs.clear()
    refresh_table(keep_selection=False)
    show_selected()


def save_caption() -> None:
    idx = current_index()
    if idx is None:
        ui.notify(t(LANG, "select_image_first"), type="warning")
        return
    j = jobs[idx]
    text = (W["caption"].value or "").strip()
    out = j.path.with_suffix(collect_settings().extension)
    out.write_text(text + "\n", encoding="utf-8")
    j.caption = text
    if j.status != "erreur":
        j.status = "ok"
    refresh_table()
    W["capfile"].text = out.name + t(LANG, "exists_tag")
    log(t(LANG, "saved_file", name=out.name))
    ui.notify(t(LANG, "caption_saved"), type="positive")


def start(indices: list[int] | None, force: bool = False) -> None:
    global settings
    if captioner.is_running():
        return
    s = collect_settings()
    if not active_model(s) and s.backend in ("ollama", "openai"):
        ui.notify(t(LANG, "select_vision_model"), type="warning")
        return
    if not jobs:
        ui.notify(t(LANG, "add_at_least_one"), type="warning")
        return
    if indices is None:
        indices = list(range(len(jobs)))
    settings = s
    s.save()
    W["btn_all"].disable()
    W["btn_sel"].disable()
    W["btn_stop"].enable()
    W["progress"].value = 0
    W["progress_label"].text = "0%"
    W["status"].text = t(LANG, "starting")
    log(t(LANG, "start_log", n=len(indices), backend=BL[s.backend],
            model=active_model(s) or t(LANG, "default_model"),
            pillow="" if Image else t(LANG, "pillow_absent")))
    captioner.start(jobs, indices, s, force)


def start_selected() -> None:
    sel = selected_indices()
    if not sel:
        ui.notify(t(LANG, "select_one_or_more"), type="warning")
        return
    start(sel)


def start_current() -> None:
    idx = current_index()
    if idx is None:
        ui.notify(t(LANG, "select_image_first"), type="warning")
        return
    start([idx], force=True)


def stop() -> None:
    if captioner.is_running():
        captioner.stop()
        log(t(LANG, "stop_requested"))


def poll_events() -> None:
    changed = False
    try:
        while True:
            ev = captioner.events.get_nowait()
            if ev[0] == "row":
                idx = ev[1]
                changed = True
                j = jobs[idx]
                if j.status == "erreur":
                    log(f"✖ {j.path.name} : {j.error}")
                elif j.status == "ok" and idx == current_index():
                    W["caption"].value = j.caption
                    W["capfile"].text = j.path.with_suffix(settings.extension).name + t(LANG, "exists_tag")
            elif ev[0] == "phase":
                if ev[2] == "chargement":
                    log(t(LANG, "loading_model_log",
                          model=active_model(settings) or t(LANG, "default_model")))
            elif ev[0] == "log":
                log(ev[1])
            elif ev[0] == "done":
                ok = sum(j.status == "ok" for j in jobs)
                err = sum(j.status == "erreur" for j in jobs)
                skip = sum(j.status == "ignoré" for j in jobs)
                log(t(LANG, "done_summary",
                      state=t(LANG, "done_stopped" if captioner.stop_event.is_set() else "done_finished"),
                      ok=ok, skip=skip, err=err))
                W["btn_all"].enable()
                W["btn_sel"].enable()
                W["btn_stop"].disable()
                ui.notify(t(LANG, "captioning_done"), type="positive")
    except queue.Empty:
        pass
    snap = captioner.progress.snapshot()
    if captioner.is_running() or changed:
        W["progress"].value = snap["fraction"]
        W["progress_label"].text = f"{snap['fraction'] * 100:.0f}%"
        W["status"].text = snap["text"]
    if changed or (captioner.is_running() and int(time.time() * 5) % 5 == 0):
        refresh_table()


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
PASTE_JS = """
<script>
document.addEventListener('paste', (ev) => {
  const t = ev.target;
  if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
  const items = (ev.clipboardData || {}).items || [];
  for (const it of items) {
    if (it.type && it.type.startsWith('image/')) {
      const file = it.getAsFile();
      const reader = new FileReader();
      reader.onload = () => emitEvent('captionz_paste', {data: reader.result, name: file.name || 'paste.png'});
      reader.readAsDataURL(file);
      ev.preventDefault();
      return;
    }
  }
});
</script>
"""


def build() -> None:
    global LANG, BL
    LANG = settings.language
    BL = backend_labels(LANG)
    s = settings
    ui.page_title(APP_TITLE)
    ui.add_body_html(PASTE_JS)
    ui.on("captionz_paste", on_paste)
    W["dark"] = ui.dark_mode(value=s.dark)

    def on_language_change() -> None:
        settings.language = W["lang"].value
        settings.save()
        ui.navigate.reload()   # the whole page is rebuilt in the new language

    with ui.header().classes("items-center justify-between px-4 py-2"):
        ui.label("Captionz").classes("text-xl font-bold")
        with ui.row().classes("items-center gap-4"):
            W["conn"] = ui.label("…").classes("text-sm opacity-80")
            W["lang"] = ui.select(language_options(LANG), value=LANG, label=t(LANG, "ui_language"),
                                  on_change=lambda e: on_language_change()).classes("w-32")
            ui.switch(t(LANG, "dark_mode")).bind_value(W["dark"], "value")

    with ui.row().classes("w-full no-wrap gap-4 p-4 items-start"):
        # ================= left column =================
        with ui.column().classes("w-3/5 gap-3"):
            with ui.card().classes("w-full"):
                ui.label(t(LANG, "engine")).classes("text-lg font-semibold")
                with ui.row().classes("w-full items-end gap-2"):
                    W["backend"] = ui.select({b: BL[b] for b in BACKENDS}, value=s.backend,
                                             label=t(LANG, "backend"), on_change=lambda e: (on_backend_change(), refresh_models())).classes("w-52")
                    W["url"] = ui.input(t(LANG, "url_ollama"), value=s.ollama_url).classes("w-52")
                    W["oa_url"] = ui.input(t(LANG, "url_openai"), value=s.openai_url).classes("w-52")
                    W["oa_key"] = ui.input(t(LANG, "api_key"), value=s.openai_key, password=True,
                                           password_toggle_button=True).classes("w-52")
                    m0 = active_model(s)
                    W["model"] = ui.select([m0] if m0 else [], value=m0 or None, label=t(LANG, "model"),
                                           on_change=lambda e: on_model_change()).classes("flex-grow")
                    ui.button(icon="refresh", on_click=refresh_models).props("flat round")
                    W["btn_models"] = ui.button(t(LANG, "lc_models_btn"), icon="folder", on_click=open_model_manager).props("flat")
                W["url"].visible = s.backend == "ollama"
                W["oa_url"].visible = W["oa_key"].visible = s.backend == "openai"
                W["btn_models"].visible = s.backend == "llamacpp"

            with ui.card().classes("w-full"):
                ui.label(t(LANG, "sources")).classes("text-lg font-semibold")
                with ui.row().classes("w-full items-end gap-2"):
                    W["path"] = ui.input(t(LANG, "path_hint")) \
                        .classes("flex-grow").on("keydown.enter", add_path_from_input)
                    W["recursive"] = ui.checkbox(t(LANG, "recursive"), value=s.recursive)
                    ui.button(t(LANG, "add"), icon="add", on_click=add_path_from_input)
                with ui.row().classes("w-full items-center gap-2"):
                    W["upload"] = ui.upload(label=t(LANG, "upload"), multiple=True,
                                            auto_upload=True, on_upload=on_upload) \
                        .props('accept="image/*"').classes("flex-grow")
                with ui.row().classes("w-full items-center gap-2"):
                    ui.label(t(LANG, "paste_hint")) \
                        .classes("text-sm opacity-70")
                    ui.space()
                    ui.button(t(LANG, "remove_selected"), icon="remove", on_click=remove_selected).props("flat")
                    ui.button(t(LANG, "clear"), icon="delete", on_click=clear_jobs).props("flat")
                    W["count"] = ui.label("0 image").classes("text-sm")

            with ui.card().classes("w-full"):
                ui.label(t(LANG, "prompt")).classes("text-lg font-semibold")
                with ui.row().classes("w-full gap-2"):
                    W["type"] = ui.select(list(CAPTION_TYPES), value=s.caption_type, label=t(LANG, "caption_type"),
                                          on_change=update_prompt_preview).classes("flex-grow")
                    W["length"] = ui.select(list(CAPTION_LENGTHS), value=s.caption_length, label=t(LANG, "length"),
                                            on_change=update_prompt_preview).classes("w-44")
                with ui.expansion(t(LANG, "extra_options"), icon="tune").classes("w-full"):
                    W["opts"] = []
                    for opt in EXTRA_OPTIONS:
                        cb = ui.checkbox(opt, value=opt in s.options, on_change=update_prompt_preview).classes("text-sm")
                        W["opts"].append((opt, cb))
                with ui.row().classes("w-full items-end gap-2"):
                    W["name"] = ui.input(t(LANG, "char_name"), value=s.name,
                                         on_change=update_prompt_preview).classes("w-72")
                    ui.label(t(LANG, "name_empty_hint")).classes("text-sm opacity-70")
                W["custom"] = ui.textarea(t(LANG, "custom_prompt"),
                                          value=s.custom_prompt, on_change=update_prompt_preview).classes("w-full").props("rows=2")
                W["preview"] = ui.textarea(t(LANG, "final_prompt")).classes("w-full").props("readonly rows=3 outlined")

            with ui.card().classes("w-full"):
                ui.label(t(LANG, "output")).classes("text-lg font-semibold")
                with ui.row().classes("w-full items-end gap-2"):
                    W["prefix"] = ui.input(t(LANG, "prefix"), value=s.prefix).classes("w-48")
                    W["suffix"] = ui.input(t(LANG, "suffix"), value=s.suffix).classes("w-48")
                    W["ext"] = ui.input(t(LANG, "extension"), value=s.extension).classes("w-24")
                    W["single"] = ui.checkbox(t(LANG, "single_line"), value=s.single_line)
                with ui.row().classes("w-full items-center gap-2"):
                    ui.label(t(LANG, "existing_captions"))
                    W["existing"] = ui.radio({"skip": t(LANG, "existing_skip"), "overwrite": t(LANG, "existing_overwrite"),
                                              "append": t(LANG, "existing_append")},
                                             value=s.existing).props("inline")

            with ui.card().classes("w-full"):
                ui.label(t(LANG, "model_section")).classes("text-lg font-semibold")
                with ui.row().classes("w-full items-end gap-2"):
                    W["temp"] = ui.number(t(LANG, "temperature"), value=s.temperature, min=0, max=1.5, step=0.1).classes("w-32")
                    W["keep"] = ui.input(t(LANG, "keep_alive"), value=str(s.keep_alive)).classes("w-44")
                    W["maxside"] = ui.number(t(LANG, "max_side"), value=s.max_side, min=0, max=4096, step=128).classes("w-44")
                    W["cpu"] = ui.checkbox(t(LANG, "force_cpu"), value=s.cpu_only)
                    W["maxtok"] = ui.number(t(LANG, "max_tokens"), value=s.max_tokens, min=0, max=8192, step=256) \
                        .classes("w-44").tooltip(t(LANG, "maxtok_tooltip"))
                    W["nothink"] = ui.checkbox(t(LANG, "no_think"), value=s.no_think) \
                        .tooltip(t(LANG, "nothink_tooltip"))
                    if Image is None:
                        W["maxside"].disable()
                        ui.label(t(LANG, "pillow_missing")).classes("text-sm opacity-70")

            with ui.card().classes("w-full"):
                with ui.row().classes("w-full items-center gap-2"):
                    W["btn_all"] = ui.button(t(LANG, "caption_all"), icon="play_arrow", on_click=lambda: start(None))
                    W["btn_sel"] = ui.button(t(LANG, "caption_selected"), icon="playlist_play", on_click=start_selected)
                    W["btn_stop"] = ui.button(t(LANG, "stop"), icon="stop", color="negative", on_click=stop)
                    W["btn_stop"].disable()
                    W["progress"] = ui.linear_progress(value=0, show_value=False).classes("flex-grow")
                    W["progress_label"] = ui.label("")
                W["status"] = ui.label("").classes("text-sm opacity-80 w-full")
                W["log"] = ui.log(max_lines=300).classes("w-full h-40 text-xs")

        # ================= right column =================
        with ui.column().classes("w-2/5 gap-3"):
            with ui.card().classes("w-full"):
                ui.label(t(LANG, "images")).classes("text-lg font-semibold")
                columns = [
                    {"name": "name", "label": t(LANG, "col_file"), "field": "name", "align": "left", "sortable": True},
                    {"name": "status", "label": t(LANG, "col_status"), "field": "status", "align": "center"},
                    {"name": "time", "label": t(LANG, "col_time"), "field": "time", "align": "center"},
                ]
                W["table"] = ui.table(columns=columns, rows=[], row_key="id", selection="multiple",
                                      pagination=0, on_select=lambda e: show_selected()).classes("w-full").props("dense")
                W["table"].add_slot("body-cell-status", """
                    <q-td :props="props">
                      <span :class="{'text-green-7': props.row.status_key==='ok', 'text-red-7': props.row.status_key==='erreur',
                                     'text-amber-8': props.row.status_key==='ignoré', 'text-blue-7': props.row.status_key==='en cours'}">
                        {{ props.value }}
                      </span>
                    </q-td>""")
                W["table"].style("max-height: 320px")

            with ui.card().classes("w-full"):
                ui.label(t(LANG, "preview")).classes("text-lg font-semibold")
                W["image"] = ui.image("").classes("w-full").style("max-height: 420px; object-fit: contain")

            with ui.card().classes("w-full"):
                ui.label(t(LANG, "caption_editable")).classes("text-lg font-semibold")
                W["caption"] = ui.textarea("").classes("w-full").props("rows=7 outlined")
                with ui.row().classes("w-full items-center gap-2"):
                    ui.button(t(LANG, "caption_this"), icon="play_arrow", on_click=start_current)
                    ui.button(t(LANG, "save_caption"), icon="save", on_click=save_caption)
                    W["capfile"] = ui.label("").classes("text-sm opacity-70")

    update_prompt_preview()
    ui.timer(0.2, poll_events)
    ui.timer(0.1, refresh_models, once=True)


def main(host: str = "127.0.0.1", port: int = 8080, show: bool = True) -> None:
    ui.run(root=build, title=APP_TITLE, host=host, port=port, show=show, reload=False,
           favicon="🖼️", dark=settings.dark)


if __name__ == "__main__":
    main()
