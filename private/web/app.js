'use strict';

const $ = (id) => document.getElementById(id);
let state = null;
let current = null; // photo being reviewed
let shownPhotos = '';
let chatting = false;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function say(text) {
  $('message').textContent = text;
  $('message').hidden = !text;
}

async function call(path, method = 'GET', body = undefined) {
  const raw = body instanceof Blob;
  const res = await fetch(path, {
    method,
    headers: body === undefined ? {} : { 'content-type': raw ? body.type : 'application/json' },
    body: body === undefined || raw ? body : JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(typeof err.detail === 'string' ? err.detail : `Request failed (${res.status}).`);
  }
  return res;
}

const get = async (path) => (await call(path)).json();
const post = async (path, body = {}) => (await call(path, 'POST', body)).json();

/** Run an action with its button disabled, showing any error. */
async function act(button, fn) {
  say('');
  if (button) button.disabled = true;
  try {
    await fn();
  } catch (e) {
    say(e.message);
  } finally {
    if (button) button.disabled = false;
    await refresh();
  }
}

async function refresh() {
  let next;
  try {
    next = await get('/api/state');
  } catch (e) {
    say(e.message === 'Failed to fetch' ? 'Fedbot is not running.' : e.message);
    return;
  }
  const wasOpen = state?.vault === 'open';
  const first = !state;
  state = next;
  const open = state.vault === 'open';
  if (first) setup();

  $('demo').hidden = !state.demo;
  $('lock').hidden = !open;
  $('worker-toggle').hidden = !open;
  $('gate').hidden = open;
  $('work').hidden = !open;

  const { state: worker, detail, usd } = state.worker;
  const names = { stopped: 'Worker off', starting: 'Worker starting, a few minutes', ready: 'Private worker ready' };
  $('worker-status').textContent = names[worker] + (usd ? ` · about $${usd.toFixed(2)}` : '');
  $('worker-toggle').textContent = worker === 'stopped' ? 'Start worker' : 'Stop worker';
  $('read').disabled = worker !== 'ready';
  $('send').disabled = worker !== 'ready' || chatting;
  if (detail) say(detail);

  if (!open) {
    const fresh = state.vault === 'missing';
    $('gate-title').textContent = fresh ? 'Create your vault' : 'Unlock your vault';
    $('gate-help').textContent = fresh
      ? 'Your IDs and draft are encrypted with this passphrase. It cannot be recovered. Use at least 12 characters.'
      : 'Enter your passphrase.';
    $('gate-submit').textContent = fresh ? 'Create vault' : 'Unlock';
    $('again-row').hidden = !fresh;
    if (wasOpen) clearPrivate();
    return;
  }
  if (!wasOpen) await loadDraft();
  showPending();
}

function clearPrivate() {
  current = null;
  shownPhotos = '';
  $('photo').removeAttribute('src');
  for (const id of ['fields', 'log', 'docs', 'lines', 'notes', 'pending']) $(id).replaceChildren();
  $('chat-text').value = '';
  $('review').hidden = true;
}

function setup() {
  $('year').textContent = state.year;
  $('form-type').append(...Object.keys(state.forms).map((f) => el('option', { value: f, textContent: f })));
  $('status').append(
    el('option', { value: '', textContent: 'Choose…', disabled: true }),
    ...Object.entries(state.statuses).map(([value, textContent]) => el('option', { value, textContent })),
  );
}

function showPending() {
  const key = `${state.photos.join()}|${current}`;
  if (key === shownPhotos) return;
  shownPhotos = key;
  if (current && !state.photos.includes(current)) current = null;
  $('pending').replaceChildren(
    ...state.photos.map((id, i) =>
      el('button', { className: 'quiet', textContent: `Photo ${i + 1}`, disabled: id === current, onclick: () => review(id) }),
    ),
  );
  $('review').hidden = !current;
  if (!current && state.photos.length) review(state.photos[0]);
}

function review(id) {
  current = id;
  $('photo').src = `/api/docs/${id}/image`;
  $('form-year').value = state.year;
  showFields({});
  $('review').hidden = false;
  showPending();
}

function showFields(values) {
  $('fields').replaceChildren(
    ...state.forms[$('form-type').value].map(([key, label, type]) => {
      const field = values[key] || { value: '', check: false };
      const input = el('input', { name: key, value: field.value, autocomplete: 'off', inputMode: type === 'text' ? 'text' : 'decimal' });
      return el('label', { className: field.check ? 'check' : '' }, label, input);
    }),
  );
}

async function loadDraft() {
  const draft = await get('/api/draft');
  $('status').value = draft.status;
  $('docs').replaceChildren(
    ...draft.docs.map((d) => {
      const remove = el('button', { className: 'quiet', textContent: 'Remove' });
      remove.onclick = () => {
        if (confirm(`Remove this ${d.form} from the draft?`)) {
          act(remove, async () => {
            await call(`/api/draft/docs/${d.id}`, 'DELETE');
            await loadDraft();
          });
        }
      };
      return el('li', {}, `${d.form} · ${d.fields.employer || d.fields.payer || 'unnamed'}`, remove);
    }),
  );
  const usd = (v) => Number(v).toLocaleString('en-US', { style: 'currency', currency: 'USD' });
  $('lines').replaceChildren(
    ...draft.lines.flatMap(([label, amount]) => [el('dt', { textContent: label }), el('dd', { textContent: usd(amount) })]),
  );
  $('notes').replaceChildren(...draft.notes.map((n) => el('li', { textContent: n })));
}

async function upload(files) {
  await act(null, async () => {
    for (const file of files) await call('/api/docs', 'POST', file);
  });
}

function addMessage(className, text = '') {
  const node = el('p', { className, textContent: text });
  $('log').append(node);
  $('log').scrollTop = $('log').scrollHeight;
  return node;
}

/** Hide calculator requests; their results are shown separately. */
const visible = (text) => text.replace(/```fb_ops[\s\S]*?(```|$)/g, '').trim();

async function send(text) {
  addMessage('you', text);
  const res = await call('/api/chat', 'POST', { text });
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  let reply = '';
  let node = null;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += value;
    const lines = buffer.split('\n');
    buffer = lines.pop();
    for (const ev of lines.filter(Boolean).map((l) => JSON.parse(l))) {
      if (ev.t === 'text') {
        reply += ev.delta;
        if (visible(reply)) {
          node ??= addMessage('bot');
          node.textContent = visible(reply);
        }
      } else if (ev.t === 'calc') {
        addMessage('calc', ev.error ? `Calculator: ${ev.error}` : `Calculated: ${JSON.stringify(ev.results)}`);
        reply = '';
        node = null;
      } else if (ev.t === 'error') {
        throw new Error(ev.message);
      }
    }
    $('log').scrollTop = $('log').scrollHeight;
  }
}

$('gate-form').onsubmit = (e) => {
  e.preventDefault();
  act($('gate-submit'), async () => {
    const fresh = state.vault === 'missing';
    const passphrase = $('passphrase').value;
    if (fresh && passphrase !== $('again').value) throw new Error('The passphrases do not match.');
    await post(`/api/vault/${fresh ? 'create' : 'unlock'}`, { passphrase });
    $('passphrase').value = $('again').value = '';
  });
};
$('lock').onclick = () => act($('lock'), () => post('/api/vault/lock'));
$('worker-toggle').onclick = () =>
  act($('worker-toggle'), () => post(`/api/worker/${state.worker.state === 'stopped' ? 'start' : 'stop'}`));

$('file').onchange = async () => {
  await upload([...$('file').files]);
  $('file').value = '';
};
$('drop').ondragover = (e) => {
  e.preventDefault();
  $('drop').classList.add('over');
};
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = (e) => {
  e.preventDefault();
  $('drop').classList.remove('over');
  upload([...e.dataTransfer.files]);
};

$('form-type').onchange = () => showFields({});
$('read').onclick = () =>
  act($('read'), async () => {
    const id = current;
    const found = await post(`/api/docs/${id}/extract`);
    if (id !== current) return;
    $('form-type').value = found.form;
    $('form-year').value = found.year;
    showFields(found.fields);
  });
$('discard').onclick = () => act($('discard'), () => call(`/api/docs/${current}`, 'DELETE'));
$('fields-form').onsubmit = (e) => {
  e.preventDefault();
  act(e.submitter, async () => {
    const fields = Object.fromEntries([...$('fields').querySelectorAll('input')].map((i) => [i.name, i.value]));
    await post(`/api/docs/${current}/confirm`, { form: $('form-type').value, year: $('form-year').value, fields });
    await loadDraft();
  });
};
$('status').onchange = () =>
  act(null, async () => {
    await post('/api/draft/status', { status: $('status').value });
    await loadDraft();
  });
$('chat-form').onsubmit = (e) => {
  e.preventDefault();
  const text = $('chat-text').value.trim();
  if (!text || chatting) return;
  chatting = true;
  $('chat-text').value = '';
  act(null, () => send(text).finally(() => { chatting = false; }));
};
$('chat-text').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    $('chat-form').requestSubmit();
  }
};

refresh();
setInterval(refresh, 5000);