"""Run with python3 app.py from the project Python environment."""

from http.client import HTTPException
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from classifier import ClassificationError, Job, Settings, classify, parse_categories


def main():
    root = tk.Tk()
    root.title("Offline Document Classifier")
    root.geometry("660x540")
    root.minsize(520, 460)
    frame = ttk.Frame(root, padding=24)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="Document classifier", font=("TkDefaultFont", 17, "bold")).pack(anchor="w")
    selected = tk.StringVar(value="")
    status = tk.StringVar(value="Choose a PDF or an image to classify it.")
    result = tk.StringVar(value="")
    file_label = ttk.Label(frame, textvariable=selected, wraplength=590)
    file_label.pack(anchor="w", pady=(14, 0))
    ttk.Label(frame, textvariable=result, font=("TkDefaultFont", 15, "bold"),
              wraplength=590).pack(anchor="w", pady=(8, 0))
    ttk.Label(frame, textvariable=status, wraplength=590).pack(anchor="w", pady=(6, 14))

    messages = Queue()
    active_job = None
    closing = False
    settings_path = Path(__file__).with_name("settings.json")

    def work(path, job, categories):
        try:
            settings = Settings.load(settings_path)
            label = classify(path, settings, job, lambda text: messages.put(("status", text)), categories)
            messages.put(("result", label))
        except ClassificationError as error:
            messages.put(("error", str(error)))
        except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
            messages.put(("error", f"Could not finish classification ({type(error).__name__}). "
                                   "Check settings.json and the local installations."))
        finally:
            messages.put(("done", ""))

    mode = tk.StringVar(value="general")
    mode_group = ttk.LabelFrame(frame, text="Classification mode", padding=10)
    mode_group.pack(fill="x", before=file_label, pady=(10, 2))
    editor = ttk.Frame(mode_group)
    ttk.Label(editor, text="One category per line. Add an optional definition after |.").pack(anchor="w")
    category_text = ScrolledText(editor, height=6, wrap="word")
    category_text.pack(fill="x", pady=(5, 0))
    try:
        defaults = Settings.load(settings_path).categories
        category_text.insert("1.0", "\n".join(f"{name} | {definition}" for name, definition in defaults.items()))
    except (ClassificationError, OSError, ValueError, TypeError):
        pass

    def show_mode():
        if mode.get() == "fixed":
            editor.pack(fill="x", pady=(8, 0))
        else:
            editor.pack_forget()

    general_button = ttk.Radiobutton(mode_group, text="General suggestion",
                                     variable=mode, value="general", command=show_mode)
    fixed_button = ttk.Radiobutton(mode_group, text="Choose from my categories",
                                   variable=mode, value="fixed", command=show_mode)
    general_button.pack(anchor="w")
    fixed_button.pack(anchor="w")

    def choose():
        nonlocal active_job
        categories = None
        if mode.get() == "fixed":
            try:
                categories = parse_categories(category_text.get("1.0", "end"))
            except ClassificationError as error:
                messagebox.showerror("Category list", str(error), parent=root)
                return
        filename = filedialog.askopenfilename(
            parent=root, initialdir=Path.home() / "Documents",
            title="Choose a document",
            filetypes=[("PDF and image files", "*.pdf *.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                       ("All files", "*")],
        )
        if filename:
            path = Path(filename)
            selected.set(path.name)
            result.set("")
            status.set("Preparing local classification…")
            for control in (button, general_button, fixed_button):
                control.state(["disabled"])
            category_text.configure(state="disabled")
            active_job = Job()
            Thread(target=work, args=(path, active_job, categories), daemon=True).start()

    def close():
        nonlocal closing
        closing = True
        if active_job:
            active_job.cancel()
            status.set("Stopping local processes…")
        else:
            root.destroy()

    def poll():
        nonlocal active_job
        try:
            while True:
                kind, value = messages.get_nowait()
                if kind == "done":
                    active_job = None
                    if closing:
                        root.destroy()
                        return
                    for control in (button, general_button, fixed_button):
                        control.state(["!disabled"])
                    category_text.configure(state="normal")
                elif not closing:
                    if kind == "result":
                        result.set(value)
                        status.set("Classification complete.")
                    else:
                        status.set(value)
        except Empty:
            root.after(100, poll)

    button = ttk.Button(frame, text="Choose file…", command=choose)
    button.pack(anchor="w")
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(100, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
