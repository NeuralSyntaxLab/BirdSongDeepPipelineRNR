"""Small window for head_label.py: label a bird's songs with a per-bird head on a trained encoder.

Pick the model run (and optionally a checkpoint), the folder of the bird folders, the bird and the days. The window
says whether a head for that bird already exists in the run (<run>/heads/<bird>). Add annotation JSON(s) to train
(or retrain) the head first. Run starts head_label.py in a separate process; its log streams into the window.
Save config / Load config read and write the same JSON as `python head_label.py --config ...`.

  python visualization_tools/head_label_gui.py [--config visualization_tools/head_label_config.json]
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from head_label import bird_dir, default_head_dir, find_head, head_summary, list_birds, list_days  # noqa: E402

DEVICES = ['auto', 'cpu', 'mps', 'cuda']
WIDGET_KEYS = {'run_dir', 'checkpoint', 'bird', 'data_dir', 'dates', 'output', 'overwrite', 'head', 'annotations',
               'train_dates', 'exclude_labels', 'max_train_songs', 'train_only', 'min_confidence', 'low_confidence',
               'max_songs', 'device', 'verified_only', 'features', 'unknown_label', 'skip_empty',
               'no_background', 'novelty_quantile'}


def config_to_argv(cfg) -> list:
    """head_label.py command line from a config dict (None / '' / [] / False are left out)."""
    argv = []
    for k, v in cfg.items():
        if k.startswith('_') or v is None or v == '' or v == [] or v is False:
            continue
        flag = '--' + k.replace('_', '-')
        if v is True:
            argv.append(flag)
        elif isinstance(v, list):
            argv += [flag] + [str(x) for x in v]
        else:
            argv.append(f'{flag}={v}')
    return argv


class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText
        self.tk, self.root = tk, root
        self.proc, self.q, self.last_output = None, queue.Queue(), None
        root.title('head_label: label songs with a trained head')
        root.columnconfigure(1, weight=1)
        V = tk.StringVar
        self.v = dict(run_dir=V(), checkpoint=V(), data_dir=V(), bird=V(), head=V(), train_dates=V(),
                      exclude_labels=V(), range=V(), min_confidence=V(value='0.0'), low_confidence=V(value='unknown'),
                      max_train_songs=V(value='400'), max_songs=V(), device=V(value='auto'), output=V(),
                      features=V(value='encoder'), unknown_label=V(value='999'),
                      novelty_quantile=V(value='0.02'))
        self.train_only, self.overwrite = tk.BooleanVar(), tk.BooleanVar()
        self.verified_only, self.skip_empty = tk.BooleanVar(), tk.BooleanVar()
        self.background = tk.BooleanVar(value=True)
        self.extra = {}  # config keys without a widget (C, test_frac, segmentation, ...): kept and passed on
        self._rescan = None
        r = 0

        def row(label, var, browse=None, combo=None):
            nonlocal r
            ttk.Label(root, text=label).grid(row=r, column=0, sticky='w', padx=6, pady=2)
            w = (ttk.Combobox(root, textvariable=var, values=combo) if combo is not None
                 else ttk.Entry(root, textvariable=var))
            w.grid(row=r, column=1, sticky='ew', padx=4, pady=2)
            if browse:
                ttk.Button(root, text='Browse…', command=browse).grid(row=r, column=2, padx=4, pady=2)
            r += 1
            return w

        row('Model run dir', self.v['run_dir'], self._browse_run)
        self.run_info = ttk.Label(root, text='', foreground='gray')
        self.run_info.grid(row=r, column=1, sticky='w', padx=4)
        r += 1
        row('Checkpoint (optional)', self.v['checkpoint'], self._browse_ckpt)
        row('Birds data dir', self.v['data_dir'], self._browse_data)
        self.bird_box = row('Bird', self.v['bird'], combo=[])
        row('Head dir (optional)', self.v['head'], self._browse_head)
        self.head_status = ttk.Label(root, text='', wraplength=640)
        self.head_status.grid(row=r, column=0, columnspan=3, sticky='w', padx=6, pady=4)
        r += 1

        ttk.Label(root, text='Annotation JSON(s)\n(train / retrain)').grid(row=r, column=0, sticky='nw', padx=6)
        self.ann = tk.Listbox(root, height=3)
        self.ann.grid(row=r, column=1, sticky='ew', padx=4, pady=2)
        bf = ttk.Frame(root)
        bf.grid(row=r, column=2, sticky='n')
        ttk.Button(bf, text='Add…', command=self._add_ann).pack(fill='x')
        ttk.Button(bf, text='Remove', command=self._remove_ann).pack(fill='x')
        r += 1
        row('Train dates (optional)', self.v['train_dates'])
        row('Exclude labels', self.v['exclude_labels'])

        ttk.Label(root, text='Days to label').grid(row=r, column=0, sticky='nw', padx=6)
        df = ttk.Frame(root)
        df.grid(row=r, column=1, sticky='ew', padx=4)
        df.columnconfigure(0, weight=1)
        self.days = tk.Listbox(df, height=8, selectmode=tk.EXTENDED, exportselection=False)
        self.days.grid(row=0, column=0, sticky='ew')
        sb = ttk.Scrollbar(df, orient='vertical', command=self.days.yview)
        sb.grid(row=0, column=1, sticky='ns')
        self.days.config(yscrollcommand=sb.set)
        bf = ttk.Frame(root)
        bf.grid(row=r, column=2, sticky='n')
        ttk.Button(bf, text='All', command=lambda: (self.days.select_set(0, 'end'), self._count())).pack(fill='x')
        ttk.Button(bf, text='None', command=lambda: (self.days.select_clear(0, 'end'), self._count())).pack(fill='x')
        r += 1
        row('or range (FROM:TO …)', self.v['range'])
        self.day_count = ttk.Label(root, text='0 days selected', foreground='gray')
        self.day_count.grid(row=r, column=1, sticky='w', padx=4)
        r += 1

        of = ttk.Frame(root)
        of.grid(row=r, column=0, columnspan=3, sticky='ew', padx=6, pady=4)
        ttk.Label(of, text='Min confidence').pack(side='left')
        tk.Spinbox(of, from_=0.0, to=1.0, increment=0.05, width=5, textvariable=self.v['min_confidence']).pack(
            side='left', padx=(2, 10))
        ttk.Label(of, text='below it').pack(side='left')
        ttk.Combobox(of, textvariable=self.v['low_confidence'], values=['unknown', 'drop'], width=8,
                     state='readonly').pack(side='left', padx=(2, 10))
        ttk.Label(of, text='Max train songs').pack(side='left')
        ttk.Entry(of, textvariable=self.v['max_train_songs'], width=6).pack(side='left', padx=(2, 10))
        ttk.Label(of, text='Max songs').pack(side='left')
        ttk.Entry(of, textvariable=self.v['max_songs'], width=6).pack(side='left', padx=(2, 10))
        ttk.Label(of, text='Device').pack(side='left')
        ttk.Combobox(of, textvariable=self.v['device'], values=DEVICES, width=6, state='readonly').pack(
            side='left', padx=(2, 10))
        ttk.Checkbutton(of, text='Train only', variable=self.train_only).pack(side='left')
        r += 1
        of = ttk.Frame(root)
        of.grid(row=r, column=0, columnspan=3, sticky='ew', padx=6, pady=2)
        ttk.Label(of, text='Features').pack(side='left')
        ttk.Combobox(of, textvariable=self.v['features'], values=['encoder', 'projector'], width=9,
                     state='readonly').pack(side='left', padx=(2, 10))
        ttk.Checkbutton(of, text='Verified songs only (training)', variable=self.verified_only).pack(side='left',
                                                                                                    padx=(0, 10))
        ttk.Label(of, text='Unknown label').pack(side='left')
        ttk.Entry(of, textvariable=self.v['unknown_label'], width=6).pack(side='left', padx=(2, 10))
        ttk.Label(of, text='New-type quantile (0 = off)').pack(side='left')
        ttk.Entry(of, textvariable=self.v['novelty_quantile'], width=5).pack(side='left', padx=(2, 10))
        ttk.Checkbutton(of, text='Skip songs without segments', variable=self.skip_empty).pack(side='left',
                                                                                              padx=(0, 10))
        ttk.Checkbutton(of, text='Background class (training)', variable=self.background).pack(side='left')
        r += 1
        row('Output JSON (optional)', self.v['output'], self._browse_out)
        ttk.Checkbutton(root, text='Overwrite an existing output', variable=self.overwrite).grid(
            row=r, column=1, sticky='w', padx=4)
        r += 1

        bf = ttk.Frame(root)
        bf.grid(row=r, column=0, columnspan=3, sticky='w', padx=6, pady=6)
        self.run_btn = ttk.Button(bf, text='Run', command=self.run)
        self.run_btn.pack(side='left')
        self.stop_btn = ttk.Button(bf, text='Stop', command=self.stop, state='disabled')
        self.stop_btn.pack(side='left', padx=4)
        ttk.Button(bf, text='Save config…', command=self.save_config).pack(side='left', padx=4)
        ttk.Button(bf, text='Load config…', command=self.load_config).pack(side='left', padx=4)
        self.open_btn = ttk.Button(bf, text='Show output', command=self.show_output, state='disabled')
        self.open_btn.pack(side='left', padx=4)
        r += 1
        self.log = ScrolledText(root, height=16, state='disabled', font=('Menlo', 11))
        self.log.grid(row=r, column=0, columnspan=3, sticky='nsew', padx=6, pady=4)
        root.rowconfigure(r, weight=1)
        r += 1
        self.status = ttk.Label(root, text='ready', relief='sunken', anchor='w')
        self.status.grid(row=r, column=0, columnspan=3, sticky='ew')

        for k in ('run_dir', 'checkpoint', 'bird', 'head'):
            self.v[k].trace_add('write', lambda *_: self.refresh_head())
        self.v['run_dir'].trace_add('write', lambda *_: self.refresh_run())
        self.v['data_dir'].trace_add('write', lambda *_: self._schedule_rescan())
        self.v['bird'].trace_add('write', lambda *_: self.refresh_days())
        self.v['range'].trace_add('write', lambda *_: self._count())
        self.days.bind('<<ListboxSelect>>', lambda e: self._count())
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh_head()

    # ---------------------------------------------------------------------------------------------------- browsing
    def _ask(self, fn, var, **kw):
        from tkinter import filedialog
        p = getattr(filedialog, fn)(parent=self.root, **kw)
        if p:
            var.set(p)

    def _browse_run(self):
        self._ask('askdirectory', self.v['run_dir'], title='Model run dir (config.json + best_*.pt)',
                  initialdir=self.v['run_dir'].get() or str(REPO / 'logs'))

    def _browse_ckpt(self):
        self._ask('askopenfilename', self.v['checkpoint'], title='Encoder checkpoint',
                  initialdir=self.v['run_dir'].get() or str(REPO / 'logs'), filetypes=[('checkpoint', '*.pt')])

    def _browse_data(self):
        self._ask('askdirectory', self.v['data_dir'], title='Folder of the bird folders',
                  initialdir=self.v['data_dir'].get() or '/Volumes')

    def _browse_head(self):
        self._ask('askdirectory', self.v['head'], title='Head dir (holds head.json)',
                  initialdir=self.v['head'].get() or self.v['run_dir'].get() or str(REPO))

    def _browse_out(self):
        self._ask('asksaveasfilename', self.v['output'], title='Annotation JSON to write', defaultextension='.json',
                  filetypes=[('JSON', '*.json')], initialdir=self._bird_dir() or str(REPO))

    def _add_ann(self):
        from tkinter import filedialog
        for p in filedialog.askopenfilenames(parent=self.root, title='Annotation JSON(s)',
                                             initialdir=self._bird_dir() or self.v['data_dir'].get() or '/Volumes',
                                             filetypes=[('JSON', '*.json')]):
            if p not in self.ann.get(0, 'end'):
                self.ann.insert('end', p)
        self.refresh_head()

    def _remove_ann(self):
        for i in reversed(self.ann.curselection()):
            self.ann.delete(i)
        self.refresh_head()

    # ---------------------------------------------------------------------------------------------------- state
    def _bird_dir(self):
        try:
            return str(bird_dir(self.v['data_dir'].get(), self.v['bird'].get())) if self.v['bird'].get() else None
        except SystemExit:
            return None

    def refresh_run(self):
        d = Path(self.v['run_dir'].get())
        if not self.v['run_dir'].get():
            self.run_info.config(text='')
        elif not (d / 'config.json').is_file():
            self.run_info.config(text='no config.json here: not a training run dir', foreground='red')
        else:
            best = sorted(d.glob('best_*.pt'))
            self.run_info.config(text=f'checkpoint: {best[0].name}' if best else 'no best_*.pt: pick a checkpoint',
                                 foreground='gray' if best else 'orange')

    def _schedule_rescan(self):
        """Rescan the data dir 400 ms after the last keystroke (listing a slow drive on every key is too slow)."""
        if self._rescan is not None:
            self.root.after_cancel(self._rescan)
        self._rescan = self.root.after(400, self._rescan_now)

    def _rescan_now(self):
        self._rescan = None
        self.refresh_birds()

    def refresh_birds(self):
        d = self.v['data_dir'].get()
        birds = list_birds(d) if os.path.isdir(d) else []
        if not birds and os.path.isdir(d) and list_days(d):
            birds = [Path(d).name]  # the bird folder itself was picked
        self.bird_box.config(values=birds)
        if len(birds) == 1 and self.v['bird'].get() not in birds:
            self.v['bird'].set(birds[0])
        self.refresh_days()

    def refresh_days(self, keep=None):
        keep = set(keep or [self.days.get(i) for i in self.days.curselection()])
        self.days.delete(0, 'end')
        bd = self._bird_dir()
        for d in (list_days(bd) if bd else {}):
            self.days.insert('end', d)
            if d in keep:
                self.days.select_set('end')
        self._count()

    def _count(self):
        rng = self.v['range'].get().split()
        n = len(self.days.curselection())
        self.day_count.config(text=f'range {" ".join(rng)} (replaces the selection)' if rng else
                              f'{n} of {self.days.size()} days selected')

    def refresh_head(self):
        bird, run, head = self.v['bird'].get(), self.v['run_dir'].get(), self.v['head'].get()
        if not bird or not (run or head):
            self.head_status.config(text='Pick a model run dir and a bird to look for its head.', foreground='gray')
            return
        try:
            h = find_head(run or None, bird, head or None)
        except OSError:
            h = None
        training = self.ann.size() > 0
        if h is not None:
            try:
                s = head_summary(h)
                hb = json.load(open(h / 'head.json')).get('bird')
            except (OSError, ValueError, KeyError) as err:
                s, hb = f'unreadable head.json ({err})', bird
            if hb != bird and not training:
                self.head_status.config(text=f'The head in {h} was trained for {hb}, not {bird} '
                                             '(set "allow_other_bird": true in a config to use it anyway)',
                                        foreground='#c00000')
            elif training:
                self.head_status.config(text=f'Head found in {h}: {s}\n→ it will be retrained (and replaced) from '
                                             'the annotation JSON(s)', foreground='#c07000')
            else:
                self.head_status.config(text=f'Head found in {h}: {s}', foreground='#108010')
        else:
            where = head or (default_head_dir(run, bird) if run else '?')
            self.head_status.config(
                text=f'No head for {bird} in {where}' + (' → it will be trained from the annotation JSON(s)'
                                                         if training else ' — add annotation JSON(s) to train one'),
                foreground='#c07000' if training else '#c00000')

    # ---------------------------------------------------------------------------------------------------- config
    def selected_dates(self):
        rng = self.v['range'].get().split()
        return rng or [self.days.get(i) for i in self.days.curselection()]

    def to_config(self) -> dict:
        g = {k: v.get().strip() for k, v in self.v.items()}
        num = (lambda s, f: f(s) if s else None)
        return dict(self.extra, run_dir=g['run_dir'] or None, checkpoint=g['checkpoint'] or None, bird=g['bird'] or None,
                    data_dir=g['data_dir'] or None, dates=self.selected_dates(), output=g['output'] or None,
                    overwrite=bool(self.overwrite.get()), head=g['head'] or None,
                    annotations=list(self.ann.get(0, 'end')), train_dates=g['train_dates'].split() or None,
                    exclude_labels=g['exclude_labels'].split(), max_train_songs=num(g['max_train_songs'], int),
                    train_only=bool(self.train_only.get()), min_confidence=num(g['min_confidence'], float),
                    low_confidence=g['low_confidence'] or None, max_songs=num(g['max_songs'], int),
                    device=None if g['device'] in ('', 'auto') else g['device'],
                    verified_only=bool(self.verified_only.get()), features=g['features'] or None,
                    unknown_label=g['unknown_label'] or None, skip_empty=bool(self.skip_empty.get()),
                    no_background=not self.background.get(),
                    novelty_quantile=num(g['novelty_quantile'], float))

    def to_argv(self) -> list:
        return config_to_argv(self.to_config())

    def apply_config(self, cfg):
        self.extra = {k: v for k, v in cfg.items() if k not in WIDGET_KEYS and not k.startswith('_') and k != 'config'}
        self.v['features'].set(cfg.get('features') or 'encoder')
        self.v['unknown_label'].set('999' if cfg.get('unknown_label') is None else str(cfg['unknown_label']))
        self.v['novelty_quantile'].set('0.02' if cfg.get('novelty_quantile') is None else str(cfg['novelty_quantile']))
        self.verified_only.set(bool(cfg.get('verified_only'))), self.skip_empty.set(bool(cfg.get('skip_empty')))
        self.background.set(not cfg.get('no_background'))
        for k in ('run_dir', 'checkpoint', 'data_dir', 'bird', 'head', 'output', 'low_confidence'):
            self.v[k].set(cfg.get(k) or ('unknown' if k == 'low_confidence' else ''))
        for k in ('min_confidence', 'max_train_songs', 'max_songs'):
            self.v[k].set('' if cfg.get(k) is None else str(cfg[k]))
        self.v['device'].set(cfg.get('device') or 'auto')
        self.v['train_dates'].set(' '.join(cfg.get('train_dates') or []))
        self.v['exclude_labels'].set(' '.join(str(x) for x in cfg.get('exclude_labels') or []))
        self.train_only.set(bool(cfg.get('train_only'))), self.overwrite.set(bool(cfg.get('overwrite')))
        self.ann.delete(0, 'end')
        for p in cfg.get('annotations') or []:
            self.ann.insert('end', p)
        dates = [str(d) for d in cfg.get('dates') or []]
        singles = [d for d in dates if ':' not in d]
        self.v['range'].set(' '.join(dates) if len(singles) < len(dates) else '')
        self.refresh_days(keep=singles)
        self.refresh_head()

    def save_config(self):
        from tkinter import filedialog
        p = filedialog.asksaveasfilename(parent=self.root, title='Save config', defaultextension='.json',
                                         initialdir=str(REPO / 'visualization_tools'), filetypes=[('JSON', '*.json')])
        if p:
            cfg = {'_comment': 'python head_label.py --config <this file>; or load it in head_label_gui.py',
                   **{k: v for k, v in self.to_config().items() if v not in (None, [], False)}}
            json.dump(cfg, open(p, 'w'), indent=2)
            self.status.config(text=f'saved {p}')

    def load_config(self, path=None):
        from tkinter import filedialog, messagebox
        p = path or filedialog.askopenfilename(parent=self.root, title='Load config', filetypes=[('JSON', '*.json')],
                                               initialdir=str(REPO / 'visualization_tools'))
        if p:
            try:
                self.apply_config(json.load(open(p)))
                self.status.config(text=f'loaded {p}')
            except (OSError, ValueError) as err:
                messagebox.showerror('Load config', f'{p}: {err}', parent=self.root)

    # ---------------------------------------------------------------------------------------------------- running
    def problems(self) -> list:
        c, out = self.to_config(), []
        import importlib.util
        missing = [m for m in ('torch', 'torchaudio', 'sklearn') if importlib.util.find_spec(m) is None]
        if sys.version_info < (3, 10) or missing:
            out.append(f'this Python ({sys.executable}, {sys.version.split()[0]}) cannot run head_label.py: it needs '
                       f'Python 3.10+ with torch, torchaudio and scikit-learn{f" (missing: {missing})" if missing else ""}.'
                       ' Start the GUI with the project environment, e.g. conda activate defualt')
        if not c['run_dir'] and not c['head']:
            out.append('pick a model run dir (or a head dir)')
        if c['run_dir'] and not (Path(c['run_dir']) / 'config.json').is_file():
            out.append(f'{c["run_dir"]} has no config.json')
        if not c['bird']:
            out.append('pick a bird')
        if not c['data_dir'] or not os.path.isdir(c['data_dir']):
            out.append('pick the birds data dir')
        if not c['train_only'] and not c['dates']:
            out.append('select at least one day (or a range), or tick Train only')
        if c['train_only'] and not c['annotations']:
            out.append('Train only needs annotation JSON(s)')
        h = find_head(c['run_dir'], c['bird'], c['head']) if c['bird'] and (c['run_dir'] or c['head']) else None
        if not c['annotations'] and c['bird'] and h is None:
            out.append(f'no head in {c["head"]}' if c['head'] else
                       f'no head for {c["bird"]}: add annotation JSON(s) to train one')
        if not c['annotations'] and h is not None and not c.get('allow_other_bird'):
            try:
                hb = json.load(open(h / 'head.json')).get('bird')
            except (OSError, ValueError):
                hb = c['bird']
            if hb != c['bird']:
                out.append(f'the head in {h} was trained for {hb}, not {c["bird"]}')
        return out

    def _write(self, text):
        self.log.config(state='normal')
        self.log.insert('end', text)
        self.log.see('end')
        self.log.config(state='disabled')

    def run(self):
        from tkinter import messagebox
        bad = self.problems()
        if bad:
            messagebox.showwarning('head_label', '\n'.join(bad), parent=self.root)
            return
        argv = [sys.executable, '-u', str(REPO / 'head_label.py'), *self.to_argv()]
        self.last_output = None
        self.open_btn.config(state='disabled')
        self._write('$ ' + ' '.join(f'"{x}"' if ' ' in x else x for x in argv) + '\n')
        try:
            self.proc = subprocess.Popen(argv, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         bufsize=1, env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        except OSError as err:
            self.proc = None
            messagebox.showerror('head_label', f'could not start head_label.py: {err}', parent=self.root)
            return
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self.run_btn.config(state='disabled'), self.stop_btn.config(state='normal')
        self.status.config(text='running…')
        self.root.after(100, self._poll)

    def _reader(self, proc):
        for line in proc.stdout:
            self.q.put(line)
        proc.wait()
        self.q.put(None)

    def _poll(self):
        done = False
        try:
            while True:
                line = self.q.get_nowait()
                if line is None:
                    done = True
                    break
                if line.startswith('wrote '):
                    self.last_output = line[6:].strip()
                self._write(line)
        except queue.Empty:
            pass
        if done:
            code = self.proc.returncode
            self.status.config(text=f'done (exit {code})' + (f': {self.last_output}' if code == 0 and
                                                              self.last_output else ''))
            self.run_btn.config(state='normal'), self.stop_btn.config(state='disabled')
            self.open_btn.config(state='normal' if self.last_output else 'disabled')
            self.proc = None
            self.refresh_head()
        else:
            self.root.after(100, self._poll)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self._write('[stopped]\n')

    def show_output(self):
        if self.last_output and os.path.exists(self.last_output):
            subprocess.run(['open', '-R', self.last_output] if sys.platform == 'darwin' else
                           ['xdg-open', str(Path(self.last_output).parent)])

    def close(self):
        self.stop()
        self.root.destroy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=None, help='head_label config JSON to fill the window with')
    a = p.parse_args()
    import tkinter as tk
    root = tk.Tk()
    root.geometry('900x860')
    app = App(root)
    if a.config:
        app.load_config(a.config)
    root.mainloop()


if __name__ == '__main__':
    main()
