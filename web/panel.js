// A small control panel: titled groups ("folders", always open) of labelled sliders, checkboxes,
// dropdowns, text fields, links and buttons.
// Setting `value` from code does not call onChange; only the user's input does.

let uid = 0;

export class Panel {
  constructor(root) { this.root = root; }
  folder(title) { return new Folder(this.root, title); }
}

class Folder {                                          // a titled group, always open
  constructor(root, title) {
    const d = document.createElement('section');
    d.className = 'folder';
    const h = document.createElement('h2');
    h.textContent = title;
    this.body = document.createElement('div');
    this.body.className = 'rows';
    d.append(h, this.body);
    root.append(d);
  }

  _row(label, hint) {
    const row = document.createElement('div');
    row.className = 'row';
    if (hint) row.title = hint;
    const l = document.createElement('label');
    l.textContent = label;
    l.htmlFor = `ctl${++uid}`;
    const ctl = document.createElement('div');
    ctl.className = 'ctl';
    row.append(l, ctl);
    this.body.append(row);
    const common = {
      set visible(b) { row.hidden = !b; },
      set label(t) { l.textContent = t; },
    };
    return { row, l, ctl, id: l.htmlFor, common };
  }

  /** log: the range moves in log2 of the value (e.g. a frequency), the number shows the value, rounded. */
  slider(label, { min, max, step, value, hint, onChange, log = false }) {
    const { row, ctl, id, common } = this._row(label, hint);
    const to = log ? Math.log2 : (v) => v, from = log ? (v) => 2 ** v : (v) => v;
    const range = Object.assign(document.createElement('input'), {
      type: 'range', id, min: to(min), max: to(max), step: log ? 'any' : step });
    const num = Object.assign(document.createElement('input'), { type: 'number', min, max, step: log ? 1 : step });
    ctl.append(range, num);
    const decimals = log ? 0 : (String(step).split('.')[1] || '').length;
    const get = () => (log ? Math.round(from(Number(range.value))) : Number(range.value));
    const show = () => { num.value = get().toFixed(decimals); };
    range.value = to(value);
    show();
    range.addEventListener('input', () => { show(); onChange?.(get()); });
    num.addEventListener('change', () => {
      const v = Number(num.value);
      if (Number.isFinite(v) && (!log || v > 0)) range.value = to(v);   // the range clamps and snaps to its step
      show();
      onChange?.(get());
    });
    return Object.defineProperties(common, {
      value: { get, set: (v) => { range.value = to(v); show(); } },
      disabled: { set: (b) => { range.disabled = num.disabled = b; row.classList.toggle('off', b); } },
      setRange: { value: (lo, hi) => { range.min = to(lo); range.max = to(hi); num.min = lo; num.max = hi; show(); } },
    });
  }

  checkbox(label, { value, hint, onChange }) {
    const { row, ctl, id, common } = this._row(label, hint);
    const box = Object.assign(document.createElement('input'), { type: 'checkbox', id, checked: value });
    ctl.append(box);
    box.addEventListener('change', () => onChange?.(box.checked));
    return Object.defineProperties(common, {
      value: { get: () => box.checked, set: (v) => { box.checked = v; } },
      disabled: { set: (b) => { box.disabled = b; row.classList.toggle('off', b); } },
    });
  }

  select(label, { options, value, hint, onChange }) {
    const { row, ctl, id, common } = this._row(label, hint);
    const sel = Object.assign(document.createElement('select'), { id });
    const fill = (opts) => sel.replaceChildren(...opts.map((o) =>
      Object.assign(document.createElement('option'), { value: o, textContent: o })));
    fill(options);
    sel.value = value;
    ctl.append(sel);
    sel.addEventListener('change', () => onChange?.(sel.value));
    return Object.defineProperties(common, {
      value: { get: () => sel.value, set: (v) => { sel.value = v; } },
      disabled: { set: (b) => { sel.disabled = b; row.classList.toggle('off', b); } },
      setOptions: { value: (opts) => { const v = sel.value; fill(opts); if (opts.includes(v)) sel.value = v; } },
    });
  }

  input(label, { value = '', placeholder = '', hint, onChange }) {
    const { ctl, id, common } = this._row(label, hint);
    const inp = Object.assign(document.createElement('input'), { type: 'text', id, value, placeholder,
                                                                 spellcheck: false, autocomplete: 'off' });
    ctl.append(inp);
    inp.addEventListener('input', () => onChange?.(inp.value));
    return Object.defineProperties(common, {
      value: { get: () => inp.value, set: (v) => { inp.value = v; } },
    });
  }

  /** A link that opens in a new tab; `href` may be a function, asked at the moment of the click. */
  link() {
    const div = document.createElement('div');
    div.className = 'note';
    const a = Object.assign(document.createElement('a'), { target: '_blank', rel: 'noopener' });
    div.append(a);
    this.body.append(div);
    let href = null;
    const go = () => { const h = typeof href === 'function' ? href() : href; if (h) a.href = h; };
    a.addEventListener('mousedown', go);
    a.addEventListener('click', go);
    return {
      set text(t) { a.textContent = t; },
      set href(h) { href = h; div.hidden = !h; go(); },
      set title(t) { a.title = t; },
    };
  }

  /** Checkboxes in two columns: `rows` is a list of rows of one cell (across both columns) or two;
   *  a cell is { label, value, hint, onChange }. Returns the controls, row by row. */
  checkGrid(rows) {
    const grid = document.createElement('div');
    grid.className = 'checkgrid';
    this.body.append(grid);
    return rows.map((cells) => cells.map(({ label, value, hint, onChange }) => {
      const l = document.createElement('label');
      if (cells.length === 1) l.className = 'span';
      if (hint) l.title = hint;
      const box = Object.assign(document.createElement('input'), { type: 'checkbox', checked: value });
      l.append(box, document.createTextNode(label));
      grid.append(l);
      box.addEventListener('change', () => onChange?.(box.checked));
      return { get value() { return box.checked; }, set value(v) { box.checked = v; } };
    }));
  }

  button(label, { hint, onClick, kind = '' }) {
    const row = document.createElement('div');
    row.className = 'row wide';
    const b = Object.assign(document.createElement('button'), { textContent: label, className: kind });
    if (hint) b.title = hint;
    row.append(b);
    this.body.append(row);
    b.addEventListener('click', () => onClick?.());
    return {
      set label(t) { b.textContent = t; },
      set disabled(v) { b.disabled = v; },
    };
  }

  text(kind = '') {
    const div = document.createElement('div');
    div.className = `note ${kind}`;
    this.body.append(div);
    return { set text(t) { div.textContent = t; }, get text() { return div.textContent; } };
  }
}
