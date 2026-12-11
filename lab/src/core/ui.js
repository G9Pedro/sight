// Small DOM helpers shared by the shell and every lab. No framework: a lab builds its panel with these.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on')) el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k in el && k !== 'list') el[k] = v;
    else el.setAttribute(k, v);
  }
  for (const c of children.flat(Infinity)) if (c != null && c !== false) el.append(c.nodeType ? c : document.createTextNode(String(c)));
  return el;
}

export function section(title, ...children) {
  return h('div', { class: 'section' }, title && h('h3', {}, title), ...children);
}

export function button(label, onClick, opts = {}) {
  return h('button', { class: opts.class || '', title: opts.title || '', disabled: opts.disabled, onClick }, label);
}

/** Numeric field. `onChange` fires on commit (Enter / blur / spinner), never on every keystroke. */
export function numberField(label, value, onChange, opts = {}) {
  const input = h('input', { type: 'number', value: fmt(value), step: opts.step ?? 'any', min: opts.min, max: opts.max });
  input.addEventListener('change', () => {
    const v = Number(input.value);
    if (Number.isFinite(v)) onChange(v);
  });
  return h('label', { class: 'field' }, label, input);
}

export function vecField(label, value, onChange, opts = {}) {
  const inputs = value.map((v, i) => {
    const input = h('input', { type: 'number', value: fmt(v), step: opts.step ?? 'any' });
    input.addEventListener('change', () => {
      const next = inputs.map((el) => Number(el.value));
      if (next.every(Number.isFinite)) onChange(next, i);
    });
    return input;
  });
  return h('label', { class: 'field vec' }, label, ...inputs);
}

export function rangeField(label, value, min, max, step, onInput) {
  const input = h('input', { type: 'range', min, max, step, value });
  input.addEventListener('input', () => onInput(Number(input.value)));
  return h('label', { class: 'field' }, label, input);
}

export function selectField(label, value, options, onChange) {
  const sel = h('select', {}, options.map(([v, text]) => h('option', { value: v, selected: v === value }, text)));
  sel.addEventListener('change', () => onChange(sel.value));
  return h('label', { class: 'field' }, label, sel);
}

export function textField(label, value, onChange, opts = {}) {
  const input = h('input', { type: 'text', value, placeholder: opts.placeholder || '' });
  input.addEventListener('change', () => onChange(input.value));
  return h('label', { class: 'field' }, label, input);
}

export function checkField(label, value, onChange) {
  const input = h('input', { type: 'checkbox', checked: value });
  input.addEventListener('change', () => onChange(input.checked));
  return h('label', { class: 'check' }, input, label);
}

export function kv(rows) {
  return h('dl', { class: 'kv' }, rows.filter(Boolean).map(([k, v]) => [h('dt', {}, k), h('dd', {}, v)]));
}

export function fmt(v, digits = 4) {
  if (!Number.isFinite(v)) return '';
  const r = Number(v.toFixed(digits));
  return String(r);
}

let toastHost;
export function toast(message, kind = '') {
  if (!toastHost) document.body.append((toastHost = h('div', { id: 'toasts' })));
  const el = h('div', { class: `toast ${kind}` }, message);
  toastHost.append(el);
  setTimeout(() => el.remove(), kind === 'bad' ? 6000 : 2600);
}

export function download(blob, name) {
  const a = h('a', { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

export function pickFiles(accept = '', multiple = true) {
  return new Promise((resolve) => {
    const input = h('input', { type: 'file', accept, multiple });
    input.addEventListener('change', () => resolve([...input.files]));
    input.click();
  });
}

const ICONS = {
  scan: '<path d="M3 8V5a2 2 0 0 1 2-2h3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M8 21H5a2 2 0 0 1-2-2v-3"/><circle cx="12" cy="12" r="3.2"/>',
  cad: '<path d="M12 3 3.5 7.5v9L12 21l8.5-4.5v-9L12 3Z"/><path d="M3.5 7.5 12 12l8.5-4.5M12 12v9"/>',
  measure: '<path d="m3 17 14-14 4 4L7 21l-4-4Z"/><path d="m7 13 2 2M10 10l2 2M13 7l2 2"/>',
  lab: '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3"/><path d="M7.5 15h9"/>',
};
export function icon(name) {
  const span = h('span');
  span.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${ICONS[name] || ICONS.lab}</svg>`;
  return span.firstChild;
}
