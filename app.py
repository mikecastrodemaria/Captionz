"""
Captionz — batch image captioning through Ollama vision models.

Entry point. Two interfaces share the same core (captionz_core.py):

    python app.py               # Tkinter desktop UI (default, stdlib only)
    python app.py --ui web      # NiceGUI web UI (pip install nicegui), opens the browser
    python app.py --ui web --port 8090 --no-browser

The Ollama layer reuses patterns from crispz-studio (cz_ollama.py): vision
detection through /api/show with a name-based fallback, images downscaled to
JPEG before upload (when Pillow is installed), stripping of <think> blocks,
configurable keep_alive / CPU mode so the model does not hog VRAM.

Features:
  - Connect to an Ollama server (configurable URL), models filtered on "vision"
  - Sources: a single file, a selection of files, a folder (recursive or not),
    or an image pasted from the clipboard (Ctrl+V)
  - Composed prompt: caption type × length × checkable options × character
    name ({name}), or a custom prompt that overrides everything
  - Final prompt preview, image preview, editable caption + save
  - Existing captions: skip / overwrite / append
  - Caption everything, only the selection, or the selected image
  - Prefix/suffix (trigger word), output extension, dark mode
  - Background processing with progress, log and clean stop

Dependencies: Python 3.10+ (stdlib). Pillow optional (preview + downscaling).
The UI language is French by default, English is available (`--lang en`, the
language combobox, or `language` in settings.json — see i18n.py).
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from captionz_core import (  # noqa: F401  (re-exported for bench.py and older imports)
    APP_TITLE, BACKENDS, CAPTION_LENGTHS, CAPTION_TYPES, DEFAULT_OLLAMA_URL, DEFAULT_OPENAI_URL,
    DEFAULT_PROMPT, EXTRA_OPTIONS, IMAGE_EXTS, Captioner, Job, OllamaClient, OpenAIBackend, Settings, active_model, build_prompt, collect_images,
    make_backend, save_pasted_image,
)
from captionz_llamacpp import DEFAULT_MODEL as LC_DEFAULT, KNOWN_MODELS as LC_KNOWN, ModelRegistry, ServerBinary, \
    set_language as lc_set_language
from i18n import backend_labels, language_options, status_label, t

try:
    from PIL import Image, ImageGrab, ImageTk  # optional: preview, downscaling, paste
except ImportError:  # pragma: no cover
    Image = ImageGrab = ImageTk = None


# --------------------------------------------------------------------------- #
# Themes
# --------------------------------------------------------------------------- #
THEMES = {
    "light": dict(bg="#f3f3f3", fg="#1b1b1b", field="#ffffff", sel="#cfe3ff", border="#c8c8c8",
                  ok="#1a7f37", err="#c62828", skip="#8a6d00", run="#0b57d0", muted="#666666"),
    "dark": dict(bg="#1e1f22", fg="#e6e6e6", field="#2b2d31", sel="#3b4b66", border="#3c3f44",
                 ok="#5ed08a", err="#ff6b6b", skip="#e0c060", run="#7fb3ff", muted="#9a9a9a"),
}


class ScrollFrame(ttk.Frame):
    """Vertically scrollable frame (for the long options list)."""

    def __init__(self, parent, height=220, **kw):
        super().__init__(parent, **kw)
        self.canvas = tk.Canvas(self, height=height, highlightthickness=0, bd=0)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.configure(yscrollcommand=vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        for w in (self.canvas, self.inner):
            w.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
            w.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120), "units")


# --------------------------------------------------------------------------- #
# Tkinter UI
# --------------------------------------------------------------------------- #
class App(tk.Tk):
    def __init__(self, lang: str | None = None):
        super().__init__()
        self.settings = Settings.load()
        if lang:                                   # --lang wins over settings.json
            self.settings.language = lang
        self.lang = self.settings.language
        lc_set_language(self.lang)
        self.title(APP_TITLE)
        self.geometry("1480x920")
        self.minsize(1100, 700)
        self.jobs: list[Job] = []
        self.captioner = Captioner()
        self.ui_queue: "queue.Queue[tuple]" = queue.Queue()
        self._preview_img = None
        self._preview_path: Path | None = None
        self._text_widgets: list[tk.Text] = []
        self._last_total = 0

        self.style = ttk.Style(self)
        self.style.theme_use("clam")
        self._build_ui()
        self.apply_theme(self.settings.dark)
        self._poll_ui_queue()
        self.after(200, self.refresh_models)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---- construction --------------------------------------------------- #
    def _build_ui(self):
        pad = {"padx": 6, "pady": 3}
        s = self.settings
        BL = backend_labels(self.lang)
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=6, pady=6)
        left = ttk.Frame(paned)
        right = ttk.Frame(paned)
        paned.add(left, weight=3)
        paned.add(right, weight=2)

        # ================= left column: settings =================
        top = ttk.LabelFrame(left, text=t(self.lang, "engine"))
        top.pack(fill="x", **pad)
        self.var_backend_label = tk.StringVar(value=BL.get(s.backend, BL["ollama"]))
        cbb = ttk.Combobox(top, textvariable=self.var_backend_label, state="readonly", width=22,
                           values=[BL[b] for b in BACKENDS])
        cbb.grid(row=0, column=0, sticky="w", **pad)
        cbb.bind("<<ComboboxSelected>>", lambda e: self._on_backend_change())
        self.var_lang = tk.StringVar(value=language_options(self.lang)[self.lang])
        self.lang_cbb = ttk.Combobox(top, textvariable=self.var_lang, state="readonly", width=12,
                                     values=list(language_options(self.lang).values()))
        self.lang_cbb.grid(row=0, column=1, sticky="w", **pad)
        self.lang_cbb.bind("<<ComboboxSelected>>", lambda e: self._on_language_change())
        self.lbl_url = ttk.Label(top, text=t(self.lang, "url_short"))
        self.lbl_url.grid(row=0, column=2, sticky="w", **pad)
        self.var_url = tk.StringVar(value=s.ollama_url)
        self.ent_url = ttk.Entry(top, textvariable=self.var_url, width=24)
        self.ent_url.grid(row=0, column=3, sticky="w", **pad)
        ttk.Label(top, text=t(self.lang, "model") + " :").grid(row=0, column=4, sticky="w", **pad)
        self.var_model = tk.StringVar(value=active_model(s))
        self.cmb_model = ttk.Combobox(top, textvariable=self.var_model, state="readonly", width=40)
        self.cmb_model.grid(row=0, column=5, sticky="we", **pad)
        ttk.Button(top, text="↻", width=3, command=self.refresh_models).grid(row=0, column=6, **pad)
        self.btn_models = ttk.Button(top, text=t(self.lang, "lc_models_btn"), command=self.open_model_manager)
        self.btn_models.grid(row=0, column=7, **pad)
        self.lbl_conn = ttk.Label(top, text="…")
        self.lbl_conn.grid(row=0, column=8, sticky="w", **pad)
        top.columnconfigure(5, weight=1)
        # second row: the OpenAI-compatible server (Unsloth, LM Studio…), enabled for that backend only
        ttk.Label(top, text=t(self.lang, "openai_server")).grid(row=1, column=0, sticky="e", **pad)
        ttk.Label(top, text=t(self.lang, "url_short")).grid(row=1, column=2, sticky="w", **pad)
        self.var_oa_url = tk.StringVar(value=s.openai_url)
        self.ent_oa_url = ttk.Entry(top, textvariable=self.var_oa_url, width=24)
        self.ent_oa_url.grid(row=1, column=3, sticky="w", **pad)
        ttk.Label(top, text=t(self.lang, "api_key") + " :").grid(row=1, column=4, sticky="w", **pad)
        self.var_oa_key = tk.StringVar(value=s.openai_key)
        self.ent_oa_key = ttk.Entry(top, textvariable=self.var_oa_key, show="•", width=40)
        self.ent_oa_key.grid(row=1, column=5, sticky="we", **pad)
        self._models_by_backend: dict[str, str] = {"ollama": s.model, "llamacpp": s.llamacpp_model,
                                                   "openai": s.openai_model, "hf": s.hf_model}
        self._on_backend_change(initial=True)

        # --- sources ---
        src = ttk.LabelFrame(left, text=t(self.lang, "sources"))
        src.pack(fill="x", **pad)
        ttk.Button(src, text=t(self.lang, "file_one"), command=self.add_file).pack(side="left", **pad)
        ttk.Button(src, text=t(self.lang, "file_several"), command=self.add_files).pack(side="left", **pad)
        ttk.Button(src, text=t(self.lang, "folder"), command=self.add_folder).pack(side="left", **pad)
        ttk.Button(src, text=t(self.lang, "paste_btn"), command=self.paste_image).pack(side="left", **pad)
        self.bind_all("<Control-v>", self._on_ctrl_v)
        self.var_recursive = tk.BooleanVar(value=s.recursive)
        ttk.Checkbutton(src, text=t(self.lang, "recursive"), variable=self.var_recursive).pack(side="left", **pad)
        ttk.Separator(src, orient="vertical").pack(side="left", fill="y", padx=8, pady=4)
        ttk.Button(src, text=t(self.lang, "remove_selected"), command=self.remove_selected).pack(side="left", **pad)
        ttk.Button(src, text=t(self.lang, "clear"), command=self.clear_jobs).pack(side="left", **pad)
        self.lbl_count = ttk.Label(src, text="0 image")
        self.lbl_count.pack(side="right", **pad)

        # --- composed prompt ---
        pf = ttk.LabelFrame(left, text=t(self.lang, "prompt"))
        pf.pack(fill="both", expand=True, **pad)
        row = ttk.Frame(pf)
        row.pack(fill="x", **pad)
        ttk.Label(row, text=t(self.lang, "caption_type") + " :").pack(side="left")
        self.var_type = tk.StringVar(value=s.caption_type)
        cb = ttk.Combobox(row, textvariable=self.var_type, state="readonly", width=30, values=list(CAPTION_TYPES))
        cb.pack(side="left", padx=4)
        ttk.Label(row, text=t(self.lang, "length") + " :").pack(side="left", padx=(12, 0))
        self.var_length = tk.StringVar(value=s.caption_length)
        cl = ttk.Combobox(row, textvariable=self.var_length, state="readonly", width=14, values=list(CAPTION_LENGTHS))
        cl.pack(side="left", padx=4)
        for w in (cb, cl):
            w.bind("<<ComboboxSelected>>", self._update_prompt_preview)

        ttk.Label(pf, text=t(self.lang, "extra_options") + " :").pack(anchor="w", padx=6)
        sf = ScrollFrame(pf, height=190)
        sf.pack(fill="x", padx=6)
        self.opt_vars: list[tuple[str, tk.BooleanVar]] = []
        for opt in EXTRA_OPTIONS:
            v = tk.BooleanVar(value=opt in s.options)
            v.trace_add("write", lambda *_: self._update_prompt_preview())
            ttk.Checkbutton(sf.inner, text=opt, variable=v).pack(anchor="w", padx=2)
            self.opt_vars.append((opt, v))

        row = ttk.Frame(pf)
        row.pack(fill="x", **pad)
        ttk.Label(row, text=t(self.lang, "char_name") + " :").pack(side="left")
        self.var_name = tk.StringVar(value=s.name)
        self.var_name.trace_add("write", lambda *_: self._update_prompt_preview())
        ttk.Entry(row, textvariable=self.var_name, width=30).pack(side="left", padx=4)
        ttk.Label(row, text=t(self.lang, "name_empty_hint")).pack(side="left", padx=4)

        ttk.Label(pf, text=t(self.lang, "custom_prompt") + " :").pack(anchor="w", padx=6)
        self.txt_custom = tk.Text(pf, height=3, wrap="word")
        self.txt_custom.pack(fill="x", padx=6)
        self.txt_custom.insert("1.0", s.custom_prompt)
        self.txt_custom.bind("<KeyRelease>", self._update_prompt_preview)
        self._text_widgets.append(self.txt_custom)

        ttk.Label(pf, text=t(self.lang, "final_prompt") + " :").pack(anchor="w", padx=6, pady=(4, 0))
        self.txt_preview = tk.Text(pf, height=4, wrap="word", state="disabled")
        self.txt_preview.pack(fill="both", expand=True, padx=6, pady=(0, 4))
        self._text_widgets.append(self.txt_preview)

        # --- output ---
        of = ttk.LabelFrame(left, text=t(self.lang, "output"))
        of.pack(fill="x", **pad)
        self.var_prefix = tk.StringVar(value=s.prefix)
        self.var_suffix = tk.StringVar(value=s.suffix)
        self.var_ext = tk.StringVar(value=s.extension)
        self.var_existing = tk.StringVar(value=s.existing)
        self.var_single = tk.BooleanVar(value=s.single_line)
        ttk.Label(of, text=t(self.lang, "prefix") + " :").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(of, textvariable=self.var_prefix, width=24).grid(row=0, column=1, **pad)
        ttk.Label(of, text=t(self.lang, "suffix") + " :").grid(row=0, column=2, sticky="w", **pad)
        ttk.Entry(of, textvariable=self.var_suffix, width=24).grid(row=0, column=3, **pad)
        ttk.Label(of, text=t(self.lang, "extension") + " :").grid(row=0, column=4, sticky="w", **pad)
        ttk.Entry(of, textvariable=self.var_ext, width=8).grid(row=0, column=5, **pad)
        ttk.Label(of, text=t(self.lang, "existing_captions")).grid(row=1, column=0, sticky="w", **pad)
        rf = ttk.Frame(of)
        rf.grid(row=1, column=1, columnspan=3, sticky="w")
        for key, val in (("existing_skip", "skip"), ("existing_overwrite", "overwrite"), ("existing_append", "append")):
            ttk.Radiobutton(rf, text=t(self.lang, key), value=val, variable=self.var_existing).pack(side="left", padx=4)
        ttk.Checkbutton(of, text=t(self.lang, "single_line"), variable=self.var_single).grid(row=1, column=4, columnspan=2, sticky="w", **pad)

        # --- model / perf ---
        mf = ttk.LabelFrame(left, text=t(self.lang, "model_section"))
        mf.pack(fill="x", **pad)
        self.var_temp = tk.DoubleVar(value=s.temperature)
        self.var_maxtok = tk.IntVar(value=s.max_tokens)
        self.var_nothink = tk.BooleanVar(value=s.no_think)
        self.var_keep = tk.StringVar(value=str(s.keep_alive))
        self.var_maxside = tk.IntVar(value=s.max_side)
        self.var_cpu = tk.BooleanVar(value=s.cpu_only)
        ttk.Label(mf, text=t(self.lang, "temperature") + " :").grid(row=0, column=0, sticky="w", **pad)
        ttk.Spinbox(mf, from_=0.0, to=1.5, increment=0.1, textvariable=self.var_temp, width=6).grid(row=0, column=1, **pad)
        ttk.Label(mf, text=t(self.lang, "keep_alive") + " :").grid(row=0, column=2, sticky="w", **pad)
        ttk.Entry(mf, textvariable=self.var_keep, width=8).grid(row=0, column=3, **pad)
        ttk.Label(mf, text=t(self.lang, "max_side") + " :").grid(row=0, column=4, sticky="w", **pad)
        sb = ttk.Spinbox(mf, from_=0, to=4096, increment=128, textvariable=self.var_maxside, width=7)
        sb.grid(row=0, column=5, **pad)
        if Image is None:
            sb.configure(state="disabled")
            ttk.Label(mf, text=t(self.lang, "pillow_missing")).grid(row=0, column=6, sticky="w")
        ttk.Checkbutton(mf, text=t(self.lang, "force_cpu"), variable=self.var_cpu).grid(row=0, column=7, sticky="w", **pad)
        ttk.Label(mf, text=t(self.lang, "max_tokens") + " :").grid(row=1, column=0, sticky="w", **pad)
        ttk.Spinbox(mf, from_=0, to=8192, increment=256, textvariable=self.var_maxtok, width=6).grid(row=1, column=1, **pad)
        ttk.Label(mf, text=t(self.lang, "maxtok_hint")).grid(
            row=1, column=2, columnspan=5, sticky="w", **pad)
        ttk.Checkbutton(mf, text=t(self.lang, "no_think"), variable=self.var_nothink).grid(row=1, column=7, sticky="w", **pad)

        # --- controls ---
        ctl = ttk.Frame(left)
        ctl.pack(fill="x", **pad)
        self.btn_start = ttk.Button(ctl, text=t(self.lang, "caption_all_start"), command=lambda: self.start(None))
        self.btn_start.pack(side="left", **pad)
        self.btn_sel = ttk.Button(ctl, text=t(self.lang, "caption_selected_start"), command=self.start_selected)
        self.btn_sel.pack(side="left", **pad)
        self.btn_stop = ttk.Button(ctl, text=t(self.lang, "stop_btn"), command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", **pad)
        ttk.Button(ctl, text=t(self.lang, "dark_mode_btn"), command=self.toggle_theme).pack(side="right", **pad)
        self.progress = ttk.Progressbar(ctl, mode="determinate", maximum=1000)
        self.progress.pack(side="left", fill="x", expand=True, **pad)
        self.lbl_progress = ttk.Label(ctl, text="")
        self.lbl_progress.pack(side="left", **pad)
        self.lbl_status = ttk.Label(left, text="", anchor="w")
        self.lbl_status.pack(fill="x", padx=12, pady=(0, 2))

        self.log = scrolledtext.ScrolledText(left, height=5, state="disabled", wrap="word")
        self.log.pack(fill="x", padx=6, pady=(0, 6))
        self._text_widgets.append(self.log)

        # ================= right column: images =================
        lf = ttk.LabelFrame(right, text=t(self.lang, "images"))
        lf.pack(fill="both", expand=True, **pad)
        cols = ("file", "status", "time")
        self.tree = ttk.Treeview(lf, columns=cols, show="headings", selectmode="extended", height=10)
        self.tree.heading("file", text=t(self.lang, "col_file"))
        self.tree.heading("status", text=t(self.lang, "col_status"))
        self.tree.heading("time", text=t(self.lang, "col_time"))
        self.tree.column("file", width=340, anchor="w")
        self.tree.column("status", width=80, anchor="center")
        self.tree.column("time", width=60, anchor="center")
        vsb = ttk.Scrollbar(lf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        pv = ttk.LabelFrame(right, text=t(self.lang, "preview"))
        pv.pack(fill="both", expand=True, **pad)
        self.canvas = tk.Canvas(pv, height=300, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self.canvas.bind("<Configure>", lambda e: self._show_preview())

        cf = ttk.LabelFrame(right, text=t(self.lang, "caption_editable"))
        cf.pack(fill="both", expand=True, **pad)
        self.txt_caption = tk.Text(cf, height=7, wrap="word")
        self.txt_caption.pack(fill="both", expand=True, padx=6, pady=4)
        self._text_widgets.append(self.txt_caption)
        bf = ttk.Frame(cf)
        bf.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Button(bf, text=t(self.lang, "caption_this_start"), command=self.start_current).pack(side="left")
        ttk.Button(bf, text=t(self.lang, "save_caption_btn"), command=self.save_caption).pack(side="left", padx=6)
        self.lbl_caption_file = ttk.Label(bf, text="")
        self.lbl_caption_file.pack(side="left", padx=6)

        self._update_prompt_preview()

    # ---- theme ------------------------------------------------------------ #
    def apply_theme(self, dark: bool):
        t = THEMES["dark" if dark else "light"]
        self.settings.dark = dark
        self.configure(bg=t["bg"])
        st = self.style
        st.configure(".", background=t["bg"], foreground=t["fg"], fieldbackground=t["field"],
                     bordercolor=t["border"], lightcolor=t["bg"], darkcolor=t["bg"], troughcolor=t["field"])
        for w in ("TFrame", "TLabel", "TLabelframe", "TCheckbutton", "TRadiobutton", "TPanedwindow"):
            st.configure(w, background=t["bg"], foreground=t["fg"])
        st.configure("TLabelframe.Label", background=t["bg"], foreground=t["fg"])
        st.configure("TButton", background=t["field"], foreground=t["fg"])
        st.map("TButton", background=[("active", t["sel"])])
        st.map("TCheckbutton", background=[("active", t["bg"])])
        st.map("TRadiobutton", background=[("active", t["bg"])])
        st.configure("TEntry", fieldbackground=t["field"], foreground=t["fg"], insertcolor=t["fg"])
        st.configure("TCombobox", fieldbackground=t["field"], foreground=t["fg"], background=t["field"],
                     arrowcolor=t["fg"])
        st.map("TCombobox", fieldbackground=[("readonly", t["field"])], foreground=[("readonly", t["fg"])])
        st.configure("TSpinbox", fieldbackground=t["field"], foreground=t["fg"], arrowcolor=t["fg"])
        st.configure("Treeview", background=t["field"], fieldbackground=t["field"], foreground=t["fg"])
        st.configure("Treeview.Heading", background=t["bg"], foreground=t["fg"])
        st.map("Treeview", background=[("selected", t["sel"])], foreground=[("selected", t["fg"])])
        st.configure("TScrollbar", background=t["field"], troughcolor=t["bg"], arrowcolor=t["fg"])
        st.configure("Horizontal.TProgressbar", background=t["run"], troughcolor=t["field"])
        self.option_add("*TCombobox*Listbox.background", t["field"])
        self.option_add("*TCombobox*Listbox.foreground", t["fg"])
        for w in self._text_widgets:
            w.configure(bg=t["field"], fg=t["fg"], insertbackground=t["fg"], selectbackground=t["sel"],
                        highlightthickness=1, highlightbackground=t["border"], relief="flat")
        self.canvas.configure(bg=t["field"])
        for c in self._all_children(self, tk.Canvas):
            if c is not self.canvas:
                c.configure(bg=t["bg"])
        self.tree.tag_configure("ok", foreground=t["ok"])
        self.tree.tag_configure("err", foreground=t["err"])
        self.tree.tag_configure("skip", foreground=t["skip"])
        self.tree.tag_configure("run", foreground=t["run"])
        self._theme = t
        self._show_preview()

    def toggle_theme(self):
        self.apply_theme(not self.settings.dark)

    @staticmethod
    def _all_children(widget, cls):
        out = []
        for c in widget.winfo_children():
            if isinstance(c, cls):
                out.append(c)
            out.extend(App._all_children(c, cls))
        return out

    # ---- UI helpers ------------------------------------------------------ #
    def _log(self, msg: str):
        self.log.configure(state="normal")
        self.log.insert("end", time.strftime("[%H:%M:%S] ") + msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _update_prompt_preview(self, _event=None):
        try:
            p = self._collect_settings().prompt
        except Exception:
            return
        self.txt_preview.configure(state="normal")
        self.txt_preview.delete("1.0", "end")
        self.txt_preview.insert("1.0", p)
        self.txt_preview.configure(state="disabled")

    def _collect_settings(self) -> Settings:
        return Settings(
            backend=self.backend,
            ollama_url=self.var_url.get().strip() or DEFAULT_OLLAMA_URL,
            model=self._models_by_backend.get("ollama", ""),
            openai_url=self.var_oa_url.get().strip() or DEFAULT_OPENAI_URL,
            openai_key=self.var_oa_key.get().strip(),
            openai_model=self._models_by_backend.get("openai", ""),
            llamacpp_model=self._models_by_backend.get("llamacpp", ""),
            hf_model=self._models_by_backend.get("hf", ""),
            llamacpp_dir=self.settings.llamacpp_dir,
            llamacpp_build=self.settings.llamacpp_build,
            caption_type=self.var_type.get(),
            caption_length=self.var_length.get(),
            options=[o for o, v in self.opt_vars if v.get()],
            name=self.var_name.get(),
            custom_prompt=self.txt_custom.get("1.0", "end").strip(),
            prefix=self.var_prefix.get(),
            suffix=self.var_suffix.get(),
            extension=self.var_ext.get().strip() or ".txt",
            recursive=self.var_recursive.get(),
            existing=self.var_existing.get(),
            temperature=float(self.var_temp.get()),
            max_tokens=int(self.var_maxtok.get() or 0),
            no_think=self.var_nothink.get(),
            single_line=self.var_single.get(),
            keep_alive=self.var_keep.get().strip() or "0",
            max_side=int(self.var_maxside.get() or 0),
            cpu_only=self.var_cpu.get(),
            dark=self.settings.dark,
            language=self.lang,
            paste_dir=self.settings.paste_dir,
            vision_blocklist=list(self.settings.vision_blocklist),
        ).normalized()

    def _update_count(self):
        n = len(self.jobs)
        self.lbl_count.configure(text=f"{n} image{'s' if n > 1 else ''}")

    def _refresh_row(self, idx: int):
        job = self.jobs[idx]
        tag = {"ok": "ok", "erreur": "err", "ignoré": "skip", "en cours": "run"}.get(job.status, "")
        if job.status == "en cours" and job.started:
            dur = f"{time.time() - job.started:.0f}s…"
        else:
            dur = f"{job.duration:.1f}s" if job.duration else ""
        self.tree.item(str(idx), values=(str(job.path), status_label(self.lang, job.status), dur), tags=(tag,))

    def _selected_indices(self) -> list[int]:
        return [int(i) for i in self.tree.selection()]

    def _current_index(self) -> int | None:
        sel = self._selected_indices()
        return sel[0] if sel else None

    # ---- preview + editable caption -------------------------------------- #
    def _on_select(self, _event=None):
        idx = self._current_index()
        if idx is None:
            return
        job = self.jobs[idx]
        self._show_preview(job.path)
        text = job.caption
        cap_file = job.path.with_suffix(self._collect_settings().extension)
        if not text and cap_file.exists():
            try:
                text = cap_file.read_text("utf-8").strip()
            except Exception:
                text = ""
        self.txt_caption.delete("1.0", "end")
        self.txt_caption.insert("1.0", text)
        self.lbl_caption_file.configure(text=cap_file.name + (" (existe)" if cap_file.exists() else ""))

    def _show_preview(self, path: Path | None = None):
        if path is not None:
            self._preview_path = path
        path = self._preview_path
        self.canvas.delete("all")
        w, h = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        th = getattr(self, "_theme", THEMES["light"])
        if path is None:
            self.canvas.create_text(w / 2, h / 2, text=t(self.lang, "no_image_selected"), fill=th["muted"])
            return
        try:
            if Image is not None:
                img = Image.open(path)
                img.thumbnail((w - 8, h - 8))
                self._preview_img = ImageTk.PhotoImage(img)
            else:
                img = tk.PhotoImage(file=str(path))  # PNG/GIF only
                f = max(1, int(max(img.width() / (w - 8), img.height() / (h - 8))) + 1)
                self._preview_img = img.subsample(f, f)
            self.canvas.create_image(w / 2, h / 2, image=self._preview_img)
        except Exception as e:  # noqa: BLE001
            self.canvas.create_text(w / 2, h / 2, text=f"{t(self.lang, 'preview_failed')}\n{e}",
                                    fill=th["muted"], justify="center")

    def save_caption(self):
        idx = self._current_index()
        if idx is None:
            messagebox.showinfo(APP_TITLE, t(self.lang, "select_image_first"))
            return
        job = self.jobs[idx]
        text = self.txt_caption.get("1.0", "end").strip()
        out = job.path.with_suffix(self._collect_settings().extension)
        out.write_text(text + "\n", encoding="utf-8")
        job.caption = text
        if job.status != "erreur":
            job.status = "ok"
        self._refresh_row(idx)
        self.lbl_caption_file.configure(text=out.name + t(self.lang, "exists_tag"))
        self._log(t(self.lang, "saved_file", name=out.name))

    # ---- backend / models ------------------------------------------------ #
    @property
    def backend(self) -> str:
        label = self.var_backend_label.get()
        return next((b for b, l in backend_labels(self.lang).items() if l == label), "ollama")

    def _on_language_change(self) -> None:
        """The combobox picks a display name: save the code, restart to apply."""
        code = next((c for c, name in language_options(self.lang).items()
                     if name == self.var_lang.get()), self.lang)
        if code == self.lang:
            return
        self.settings.language = code
        self.settings.save()
        messagebox.showinfo(APP_TITLE, t(self.lang, "lang_restart_note"))

    def _on_backend_change(self, initial: bool = False):
        b = self.backend
        state = "normal" if b == "ollama" else "disabled"
        self.ent_url.configure(state=state)
        for w in (self.ent_oa_url, self.ent_oa_key):
            w.configure(state="normal" if b == "openai" else "disabled")
        self.btn_models.configure(state="normal" if b == "llamacpp" else "disabled")
        self.var_model.set(self._models_by_backend.get(b, ""))
        self.cmb_model.bind("<<ComboboxSelected>>", lambda e: self._models_by_backend.__setitem__(self.backend, self.var_model.get()))
        if not initial:
            self.refresh_models()

    def _lc_registry(self) -> ModelRegistry:
        from captionz_llamacpp import DEFAULT_DIR
        return ModelRegistry(Path(self.settings.llamacpp_dir) if self.settings.llamacpp_dir else DEFAULT_DIR)

    def refresh_models(self):
        b = self.backend
        url = self.var_url.get().strip() or DEFAULT_OLLAMA_URL
        oa_url, oa_key = self.var_oa_url.get().strip(), self.var_oa_key.get().strip()
        self.lbl_conn.configure(text="…")

        def work():
            try:
                if b == "ollama":
                    models = OllamaClient(url, timeout=15).list_vision_models(self.settings.vision_blocklist)
                elif b == "llamacpp":
                    models = self._lc_registry().list() or [LC_DEFAULT["name"]]
                elif b == "openai":
                    models = OpenAIBackend(oa_url, oa_key).list_models()
                else:
                    from captionz_hf import HF_MODELS
                    models = list(HF_MODELS)
                self.ui_queue.put(("models", (b, models), None))
            except Exception as e:  # noqa: BLE001
                self.ui_queue.put(("models", (b, []), str(e)))

        threading.Thread(target=work, daemon=True).start()

    def _apply_models(self, payload, error: str | None):
        b, models = payload
        if b != self.backend:
            return
        if error:
            self.lbl_conn.configure(text=t(self.lang, "offline") if b in ("ollama", "openai")
                                    else t(self.lang, "error_short"))
            what = {"ollama": t(self.lang, "cannot_reach_ollama"),
                    "openai": t(self.lang, "cannot_reach_openai")}.get(b, t(self.lang, "error_generic"))
            self._log(t(self.lang, "what_log", what=what, e=error))
            self.cmb_model["values"] = []
            return
        self.cmb_model["values"] = models
        if models:
            if self.var_model.get() not in models:
                self.var_model.set(models[0])
            self._models_by_backend[b] = self.var_model.get()
            if b == "llamacpp":
                have = self._lc_registry().list()
                self.lbl_conn.configure(text=t(self.lang, "lc_local_count", n=len(have)) if have
                                        else t(self.lang, "lc_default_note"))
            elif b == "openai":
                self.lbl_conn.configure(text=t(self.lang, "openai_choose", n=len(models)))
            else:
                self.lbl_conn.configure(text=t(self.lang, "vision_count", n=len(models)))
        else:
            self.lbl_conn.configure(text=t(self.lang, "no_models") if b == "openai"
                                    else t(self.lang, "no_vision_models"))
            if b == "ollama":
                self._log(t(self.lang, "no_vision_found"))

    # ---- llama.cpp model manager ----------------------------------------- #
    def open_model_manager(self):
        reg = self._lc_registry()
        win = tk.Toplevel(self)
        win.title(t(self.lang, "lc_manager_title"))
        win.geometry("720x460")
        win.transient(self)
        pad = {"padx": 6, "pady": 4}
        ttk.Label(win, text=t(self.lang, "folder_label", path=reg.models_dir)).pack(anchor="w", **pad)
        lb = tk.Listbox(win, height=8)
        lb.pack(fill="both", expand=True, padx=6)
        th = getattr(self, "_theme", THEMES["light"])
        lb.configure(bg=th["field"], fg=th["fg"], selectbackground=th["sel"])

        def fill():
            lb.delete(0, "end")
            for m in reg.list():
                info = reg.info(m)
                lb.insert("end", f"{m}   [{info.get('source', '?')}]  {info.get('repo') or info.get('ollama_name') or ''}")
            self.refresh_models()

        def run(label, fn):
            def worker():
                self.ui_queue.put(("log", t(self.lang, "act_start", label=label)))
                try:
                    fn(lambda m: self.ui_queue.put(("log", m)))
                    self.ui_queue.put(("log", t(self.lang, "act_done", label=label)))
                except Exception as e:  # noqa: BLE001
                    self.ui_queue.put(("log", t(self.lang, "act_fail", label=label, e=e)))
                self.after(0, fill)
            threading.Thread(target=worker, daemon=True).start()

        row1 = ttk.Frame(win); row1.pack(fill="x", **pad)
        ttk.Label(row1, text=t(self.lang, "download_hf") + " :").pack(side="left")
        var_known = tk.StringVar(value=LC_DEFAULT["name"])
        ttk.Combobox(row1, textvariable=var_known, state="readonly", width=34, values=list(LC_KNOWN)).pack(side="left", padx=4)
        ttk.Button(row1, text=t(self.lang, "download"), command=lambda: run(
            t(self.lang, "act_download", name=var_known.get()),
            lambda log: reg.add_known(var_known.get(), log))).pack(side="left")

        row2 = ttk.Frame(win); row2.pack(fill="x", **pad)
        ttk.Label(row2, text=t(self.lang, "import_from_ollama") + " :").pack(side="left")
        var_oll = tk.StringVar()
        cmb_oll = ttk.Combobox(row2, textvariable=var_oll, state="readonly", width=44)
        cmb_oll.pack(side="left", padx=4)
        try:
            cmb_oll["values"] = reg.ollama_vision_models()
            if cmb_oll["values"]:
                var_oll.set(cmb_oll["values"][0])
        except Exception:
            pass
        ttk.Button(row2, text=t(self.lang, "import"), command=lambda: var_oll.get() and run(
            t(self.lang, "act_import", name=var_oll.get()),
            lambda log: reg.import_from_ollama(var_oll.get(), None, log))).pack(side="left")

        row3 = ttk.Frame(win); row3.pack(fill="x", **pad)
        def selected():
            sel = lb.curselection()
            return lb.get(sel[0]).split("   ")[0] if sel else ""
        ttk.Button(row3, text=t(self.lang, "use"), command=lambda: (self._models_by_backend.__setitem__("llamacpp", selected()),
                                                            self.var_model.set(selected()))).pack(side="left")
        ttk.Button(row3, text=t(self.lang, "update"), command=lambda: selected() and run(
            t(self.lang, "act_update", name=selected()),
            lambda log: reg.update_from_source(selected(), log))).pack(side="left", padx=4)
        ttk.Button(row3, text=t(self.lang, "delete"), command=lambda: selected() and messagebox.askyesno(
            APP_TITLE, t(self.lang, "delete_confirm", name=selected()))
            and (reg.remove(selected()), fill())).pack(side="left", padx=4)
        ttk.Separator(row3, orient="vertical").pack(side="left", fill="y", padx=8)
        binary = ServerBinary(reg.models_dir.parent, self.settings.llamacpp_build)
        cur = binary.current()
        ttk.Label(row3, text=t(self.lang, "srv_status", v=cur["tag"] + " " + cur["build"] if cur
                               else t(self.lang, "not_installed"))).pack(side="left")
        ttk.Button(row3, text=t(self.lang, "update_server"), command=lambda: run(
            t(self.lang, "act_update_server"), lambda log: binary.update(log))).pack(side="left", padx=4)
        ttk.Label(win, text=t(self.lang, "downloads_in_main_log"),
                  foreground=th["muted"]).pack(anchor="w", **pad)
        fill()

    # ---- sources --------------------------------------------------------- #
    def _add_paths(self, paths: list[Path]):
        images = collect_images(paths, self.var_recursive.get())
        existing = {j.path for j in self.jobs}
        added = 0
        for img in images:
            if img in existing:
                continue
            self.jobs.append(Job(img))
            idx = len(self.jobs) - 1
            self.tree.insert("", "end", iid=str(idx),
                             values=(str(img), status_label(self.lang, "en attente"), ""))
            added += 1
        self._update_count()
        self._log(t(self.lang, "added_log_dup", added=added, dup=len(images) - added))
        if added and not self.tree.selection():
            first = str(len(self.jobs) - added)
            self.tree.selection_set(first)
            self.tree.see(first)

    def add_file(self):
        f = filedialog.askopenfilename(title=t(self.lang, "choose_image"), filetypes=self._filetypes())
        if f:
            self._add_paths([Path(f)])

    def add_files(self):
        fs = filedialog.askopenfilenames(title=t(self.lang, "choose_images"), filetypes=self._filetypes())
        if fs:
            self._add_paths([Path(f) for f in fs])

    def add_folder(self):
        d = filedialog.askdirectory(title=t(self.lang, "choose_folder"))
        if d:
            self._add_paths([Path(d)])

    def _filetypes(self):
        pat = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        return [(t(self.lang, "filetype_images"), pat), (t(self.lang, "filetype_all"), "*.*")]

    # ---- paste from clipboard -------------------------------------------- #
    def _on_ctrl_v(self, event):
        # keep the normal paste behaviour inside text fields
        if isinstance(event.widget, (tk.Text, tk.Entry, ttk.Entry, ttk.Combobox, ttk.Spinbox)):
            return
        self.paste_image()

    def paste_image(self):
        """Clipboard -> list. Three cases: a bitmap (screenshot, browser "copy
        image") saved as PNG in the paste folder; files copied in the file
        explorer; or a path pasted as text."""
        paths: list[Path] = []
        data = None
        if ImageGrab is not None:
            try:
                data = ImageGrab.grabclipboard()
            except Exception as e:  # noqa: BLE001
                self._log(t(self.lang, "clipboard_unreadable", e=e))
        if isinstance(data, list):                       # files copied in the explorer
            paths = [Path(p) for p in data]
        elif data is not None and Image is not None and isinstance(data, Image.Image):
            out = save_pasted_image(data, self.settings.paste_path)
            paths = [out]
            self._log(t(self.lang, "pasted_saved", out=out))
        else:                                            # text: file path(s)
            try:
                txt = self.clipboard_get()
            except tk.TclError:
                txt = ""
            for line in txt.replace('"', "").splitlines():
                p = Path(line.strip())
                if line.strip() and p.exists():
                    paths.append(p)
        if not paths:
            msg = t(self.lang, "no_clipboard_image")
            if ImageGrab is None:
                msg += t(self.lang, "clipboard_pillow_hint")
            self._log(msg)
            return
        self._add_paths(paths)
        last = str(len(self.jobs) - 1)
        self.tree.selection_set(last)
        self.tree.see(last)
        self._on_select()

    def remove_selected(self):
        if self.captioner.is_running():
            return
        sel = set(self._selected_indices())
        if not sel:
            return
        self.jobs = [j for i, j in enumerate(self.jobs) if i not in sel]
        self._rebuild_tree()

    def clear_jobs(self):
        if self.captioner.is_running():
            return
        self.jobs.clear()
        self._rebuild_tree()
        self._preview_path = None
        self._show_preview()
        self.txt_caption.delete("1.0", "end")
        self.lbl_caption_file.configure(text="")

    def _rebuild_tree(self):
        self.tree.delete(*self.tree.get_children())
        for idx, job in enumerate(self.jobs):
            self.tree.insert("", "end", iid=str(idx), values=("", "", ""))
            self._refresh_row(idx)
        self._update_count()

    # ---- run ------------------------------------------------------------- #
    def start_selected(self):
        sel = self._selected_indices()
        if not sel:
            messagebox.showinfo(APP_TITLE, t(self.lang, "select_one_or_more"))
            return
        self.start(sel)

    def start_current(self):
        idx = self._current_index()
        if idx is None:
            messagebox.showinfo(APP_TITLE, t(self.lang, "select_image_first"))
            return
        self.start([idx], force=True)  # explicitly requested: always overwrite

    def start(self, indices: list[int] | None, force: bool = False):
        if self.captioner.is_running():
            return
        s = self._collect_settings()
        if not active_model(s) and s.backend in ("ollama", "openai"):
            messagebox.showwarning(APP_TITLE, t(self.lang, "select_vision_model"))
            return
        if not self.jobs:
            messagebox.showwarning(APP_TITLE, t(self.lang, "add_at_least_one"))
            return
        if indices is None:
            indices = list(range(len(self.jobs)))
        self.settings = s
        s.save()
        for b in (self.btn_start, self.btn_sel):
            b.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.progress.configure(value=0)
        self.lbl_progress.configure(text="0%")
        self.lbl_status.configure(text=t(self.lang, "starting"))
        self._log(t(self.lang, "start_log", n=len(indices), backend=backend_labels(self.lang)[s.backend],
                    model=active_model(s) or t(self.lang, "default_model"),
                    pillow="" if Image else t(self.lang, "pillow_absent")))
        self.captioner.start(self.jobs, indices, s, force)

    def stop(self):
        if self.captioner.is_running():
            self.captioner.stop()
            self._log(t(self.lang, "stop_requested"))

    # ---- UI loop --------------------------------------------------------- #
    def _poll_ui_queue(self):
        try:
            while True:
                kind, a, b = self.ui_queue.get_nowait()
                if kind == "models":
                    self._apply_models(a, b)
        except queue.Empty:
            pass
        try:
            while True:
                ev = self.captioner.events.get_nowait()
                if ev[0] == "row":
                    idx = ev[1]
                    self._refresh_row(idx)
                    job = self.jobs[idx]
                    if job.status == "erreur":
                        self._log(f"✖ {job.path.name} : {job.error}")
                    elif job.status == "ok" and idx == self._current_index():
                        self.txt_caption.delete("1.0", "end")
                        self.txt_caption.insert("1.0", job.caption)
                        self.lbl_caption_file.configure(
                            text=job.path.with_suffix(self.settings.extension).name + " (existe)")
                elif ev[0] == "phase":
                    if ev[2] == "chargement":
                        self._log(t(self.lang, "loading_model_log",
                                    model=active_model(self.settings) or t(self.lang, "default_model")))
                elif ev[0] == "log":
                    self._log(ev[1])
                elif ev[0] == "done":
                    self._on_done()
        except queue.Empty:
            pass
        try:
            while True:
                kind, a, b = self.ui_queue.get_nowait()
                if kind == "log":
                    self._log(a)
        except queue.Empty:
            pass
        if self.captioner.is_running():  # live status: phase, timer, %, ETA
            snap = self.captioner.progress.snapshot()
            self.progress.configure(value=int(snap["fraction"] * 1000))
            self.lbl_progress.configure(text=f"{snap['fraction'] * 100:.0f}%")
            self.lbl_status.configure(text=snap["text"])
            for i, j in enumerate(self.jobs):
                if j.status == "en cours":
                    self._refresh_row(i)
        self.after(100, self._poll_ui_queue)

    def _on_done(self):
        ok = sum(j.status == "ok" for j in self.jobs)
        err = sum(j.status == "erreur" for j in self.jobs)
        skip = sum(j.status == "ignoré" for j in self.jobs)
        stopped = self.captioner.stop_event.is_set()
        snap = self.captioner.progress.snapshot()
        self.progress.configure(value=int(snap["fraction"] * 1000))
        self.lbl_progress.configure(text=f"{snap['fraction'] * 100:.0f}%")
        self.lbl_status.configure(text=snap["text"])
        self._log(t(self.lang, "done_summary",
                      state=t(self.lang, "done_stopped" if stopped else "done_finished"),
                      ok=ok, skip=skip, err=err) + f" · {snap['text']}")
        for b in (self.btn_start, self.btn_sel):
            b.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    def _on_close(self):
        if self.captioner.is_running():
            if not messagebox.askyesno(APP_TITLE, t(self.lang, "quit_confirm")):
                return
            self.captioner.stop()
        try:
            self._collect_settings().save()
        except Exception:
            pass
        self.destroy()


# --------------------------------------------------------------------------- #
# Entry point: choose the UI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Captionz — Ollama vision captioning")
    ap.add_argument("--ui", choices=["tk", "web"], default="tk",
                    help="tk = Tkinter desktop UI (default), web = NiceGUI web UI")
    ap.add_argument("--port", type=int, default=8080, help="web UI port (default 8080)")
    ap.add_argument("--host", default="127.0.0.1", help="web UI host (default 127.0.0.1; 0.0.0.0 to expose on the LAN)")
    ap.add_argument("--no-browser", action="store_true", help="web UI: do not open the browser automatically")
    ap.add_argument("--lang", choices=["fr", "en"], default="",
                    help="UI language (default: the one saved in settings.json, fr)")
    a = ap.parse_args(argv)
    if a.ui == "web":
        try:
            import webui
        except ImportError as e:
            sys.exit(f"NiceGUI is not installed ({e}). Run: pip install nicegui")
        webui.main(host=a.host, port=a.port, show=not a.no_browser)
    else:
        App(lang=a.lang or None).mainloop()


if __name__ == "__main__":
    main()
