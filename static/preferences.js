/* ── User preferences: review, confirm, dismiss, forget ──────────────────
   The server owns the learning (services/preferences.py).  This panel only
   renders evidence and sends explicit decisions; nothing here infers or
   applies a preference in the browser.  DOM nodes are built with textContent,
   never innerHTML, because labels can come from user-saved cities.
*/
const PreferencesUI = (() => {
  const TAB_LABELS = {
    suggested: 'Suggested',
    confirmed: 'Confirmed',
    shortlist: 'Shortlist',
    profile: 'Profile',
    dismissed: 'Dismissed',
  };

  let profile = null;
  let tab = 'suggested';
  let busy = false;
  let bound = false;

  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  };

  async function api(path = '', options = {}) {
    const auth = window.AppAuth ? await window.AppAuth.headers() : {};
    const response = await fetch('/api/preferences' + path, {
      ...options,
      headers: { 'Content-Type': 'application/json', ...auth, ...(options.headers || {}) },
    });
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        detail = body.detail || detail;
      } catch (_) { /* a non-JSON error is still an error */ }
      throw new Error(detail);
    }
    return response.json();
  }

  function overlay() { return document.getElementById('prefs-overlay'); }
  function bodyEl() { return document.getElementById('prefs-body'); }
  function badgeEl() { return document.getElementById('prefs-count'); }
  function tokenInputEl() { return document.getElementById('prefs-token'); }
  function accessStatusEl() { return document.getElementById('prefs-access-status'); }

  function loadError(error) {
    const message = String((error && error.message) || error);
    return /owner token required/i.test(message)
      ? 'Enter the owner token above to open your preferences.'
      : 'Could not load preferences: ' + message;
  }

  async function updateAccess() {
    const status = accessStatusEl();
    const clear = document.getElementById('prefs-token-clear');
    if (!status) return;
    const value = window.AppAuth ? await window.AppAuth.token() : '';
    const manual = Boolean(window.AppAuth && window.AppAuth.hasManualToken && window.AppAuth.hasManualToken());
    if (!value) {
      status.textContent = 'Token needed.';
      status.className = 'prefs-access-status needed';
    } else if (manual) {
      status.textContent = 'Token saved for this tab.';
      status.className = 'prefs-access-status ready';
    } else {
      status.textContent = 'Token active automatically.';
      status.className = 'prefs-access-status ready';
    }
    if (clear) clear.hidden = !manual;
  }

  async function saveToken() {
    const input = tokenInputEl();
    if (!input || !window.AppAuth) return;
    const value = input.value.trim();
    if (!value) {
      const status = accessStatusEl();
      if (status) {
        status.textContent = 'Paste a token first.';
        status.className = 'prefs-access-status needed';
      }
      input.focus();
      return;
    }
    window.AppAuth.setToken(value);
    input.value = '';
    await updateAccess();
    try {
      await load();
    } catch (error) {
      bodyEl().replaceChildren(empty(loadError(error)));
    }
  }

  async function clearToken() {
    if (window.AppAuth) window.AppAuth.clearToken();
    const input = tokenInputEl();
    if (input) input.value = '';
    await updateAccess();
    try {
      await load();
    } catch (error) {
      bodyEl().replaceChildren(empty(loadError(error)));
    }
  }

  function pretty(key) {
    return String(key || '').replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
  }

  function labelMap(p) {
    const map = {};
    [...(p.confirmed || []), ...(p.suggested || []), ...(p.dismissed || [])].forEach(item => {
      map[item.key] = item.label;
    });
    return map;
  }

  function initialTab(p) {
    const suggested = p.suggested || [];
    const hasOther = suggested.some(item => item.kind !== 'shortlist');
    const hasShortlist = suggested.some(item => item.kind === 'shortlist');
    return !hasOther && hasShortlist ? 'shortlist' : 'suggested';
  }

  function formatNumber(value, p) {
    const n = Number(value);
    if (!Number.isFinite(n)) return String(value);
    const metric = (p.value || {}).metric || '';
    const text = n.toLocaleString(undefined, { maximumFractionDigits: 2 });
    return (metric.includes('price') || metric === 'max_hoa') ? '$' + text : text;
  }

  function valueLine(p, labels) {
    const value = p.value || {};
    if (p.kind === 'tolerance') {
      const stated = Number(value.stated);
      const suggested = Number(value.suggested);
      if (Number.isFinite(stated) && Number.isFinite(suggested)) {
        const money = value.criterion === 'max_price';
        const format = n => money
          ? '$' + n.toLocaleString(undefined, { maximumFractionDigits: 0 })
          : n.toLocaleString(undefined, { maximumFractionDigits: 0 }) + ' min';
        return 'Stated ' + format(stated) + '  →  ' + format(suggested);
      }
    }
    if (p.kind === 'bundle') {
      const members = value.members || [];
      if (!members.length) return '';
      return members.map(key => labels[key] || pretty(String(key).split(':').pop())).join('  +  ');
    }
    if (p.kind === 'filter') {
      if (value.value !== undefined && value.value !== null && value.value !== '') return String(value.value);
      if (value.median !== undefined && value.median !== null) {
        let text = 'Typical: ' + formatNumber(value.median, p);
        if (value.min !== null && value.max !== null && value.min !== value.max) {
          text += '  (range ' + formatNumber(value.min, p) + '–' + formatNumber(value.max, p) + ')';
        }
        return text;
      }
    }
    if (p.kind === 'shortlist') {
      if (value.houses) return value.houses + ' saved home' + (value.houses === 1 ? '' : 's');
      if (value.value) return String(value.value);
    }
    return '';
  }

  function evidenceLine(p) {
    const items = (p.evidence || []).filter(item => item && (item.at || item.agent));
    if (!items.length) return '';
    const parts = items.slice(0, 2).map(item => {
      const when = item.at ? String(item.at).slice(0, 10) : '';
      return [item.agent && item.agent !== 'combined' ? item.agent : 'pattern', when].filter(Boolean).join(' · ');
    });
    return 'Evidence: ' + parts.join('  ·  ');
  }

  function toleranceEvidence(p) {
    if (p.kind !== 'tolerance') return '';
    const value = p.value || {};
    const houses = Array.isArray(value.houses) ? value.houses : [];
    if (!houses.length) return '';
    const money = value.criterion === 'max_price';
    const parts = houses.slice(0, 3).map(house => {
      const name = house.address || house.house_id || 'Saved home';
      const amount = Number(house.value);
      const shown = Number.isFinite(amount)
        ? (money ? '$' : '') + amount.toLocaleString(undefined, { maximumFractionDigits: 0 }) + (money ? '' : ' min')
        : String(house.value);
      return name + ' · ' + shown;
    });
    if (houses.length > 3) parts.push('+' + (houses.length - 3) + ' more');
    return 'Hearted homes: ' + parts.join('  ·  ');
  }

  function card(p, labels) {
    const wrapper = el('div', 'prefs-card');
    const head = el('div', 'prefs-card-head');
    head.append(el('span', 'prefs-chip ' + p.kind, p.kind_label || p.kind));
    head.append(el('span', 'prefs-confidence ' + p.confidence_label, p.confidence_label));
    wrapper.append(head);
    wrapper.append(el('div', 'prefs-card-label', p.label));
    wrapper.append(el('div', 'prefs-why', p.why || ''));
    const value = valueLine(p, labels);
    if (value) wrapper.append(el('div', 'prefs-value', value));
    if (p.applies_to) wrapper.append(el('div', 'prefs-applies', '↳ ' + p.applies_to));
    const evidence = p.kind === 'tolerance' ? toleranceEvidence(p) : evidenceLine(p);
    if (evidence) wrapper.append(el('div', 'prefs-evidence', evidence));

    const actions = el('div', 'prefs-actions');
    if (p.status === 'suggested') {
      actions.append(actionButton('Confirm', 'confirm', p.key, 'primary'));
      actions.append(actionButton('Not now', 'dismiss', p.key, 'quiet'));
    } else if (p.status === 'confirmed') {
      actions.append(actionButton('Reset', 'reset', p.key, 'quiet'));
    } else if (p.status === 'dismissed') {
      actions.append(actionButton('Try again', 'reset', p.key, 'primary'));
    }
    wrapper.append(actions);
    return wrapper;
  }

  function actionButton(label, action, key, cls) {
    const button = el('button', 'prefs-btn ' + (cls || ''), label);
    button.type = 'button';
    button.dataset.action = action;
    button.dataset.key = key;
    return button;
  }

  function empty(text) {
    return el('div', 'prefs-empty', text);
  }

  function list(items, labels, emptyText, note) {
    const fragment = document.createDocumentFragment();
    if (note) fragment.append(el('div', 'prefs-section-note', note));
    if (!items.length) {
      fragment.append(empty(emptyText));
      return fragment;
    }
    items.forEach(item => fragment.append(card(item, labels)));
    return fragment;
  }

  function profileView(p) {
    const fragment = document.createDocumentFragment();
    fragment.append(el(
      'div',
      'prefs-section-note',
      'Profile facts are the few things that transfer between searches. They are explicit, not inferred; the work location is set in the Commute tab.'
    ));
    if (p.summary && p.summary.search_profile) {
      const summary = el('div', 'prefs-card');
      summary.append(el('div', 'prefs-card-head'));
      summary.querySelector('.prefs-card-head').append(el('span', 'prefs-chip bundle', 'Search style'));
      summary.append(el('div', 'prefs-card-label', p.summary.search_profile));
      summary.append(el('div', 'prefs-why', 'Built from the filters, themes and data layers that recur together. Confirm the individual parts to make them defaults.'));
      fragment.append(summary);
    }
    const facts = Object.entries(p.facts || {});
    if (!facts.length) {
      fragment.append(empty('No profile facts yet. Set a work location in the Commute tab, or add one through the preferences API.'));
      return fragment;
    }
    facts.forEach(([key, item]) => {
      const row = el('div', 'prefs-fact');
      const left = el('div');
      left.append(el('div', 'prefs-fact-key', pretty(key)));
      let value = item.value;
      if (key === 'work_location' && value && typeof value === 'object') {
        value = value.label || value.address || [value.lat, value.lon].filter(v => v !== undefined && v !== null).join(', ');
      } else if (value && typeof value === 'object') {
        value = JSON.stringify(value);
      }
      left.append(el('div', 'prefs-fact-val', String(value === undefined || value === null ? '—' : value)));
      left.append(el('div', 'prefs-fact-meta', [item.source || 'explicit', item.updated_at ? String(item.updated_at).slice(0, 10) : ''].filter(Boolean).join(' · ')));
      const forget = el('button', 'prefs-btn quiet', 'Forget');
      forget.type = 'button';
      forget.dataset.action = 'forget-fact';
      forget.dataset.key = key;
      row.append(left, forget);
      fragment.append(row);
    });
    return fragment;
  }

  function render() {
    const body = bodyEl();
    if (!body) return;
    body.replaceChildren();
    if (!profile) {
      body.append(empty('Loading your preferences…'));
      return;
    }
    if (!profile.enabled) {
      body.append(empty('The preference layer is disabled in this installation.'));
      return;
    }
    const labels = labelMap(profile);
    if (tab === 'profile') {
      body.append(profileView(profile));
    } else if (tab === 'confirmed') {
      body.append(list(profile.confirmed, labels,
        'Nothing confirmed yet. Confirm a suggestion to make it a durable default.',
        'Confirmed preferences are yours. A rebuild never demotes them, and they survive the evidence expiring.'));
    } else if (tab === 'dismissed') {
      body.append(list(profile.dismissed, labels,
        'No dismissed suggestions.',
        'Dismissed suggestions stay quiet during their cooling-off window. “Try again” lets the evidence speak.'));
    } else if (tab === 'shortlist') {
      const shortlist = [...(profile.suggested || []), ...(profile.confirmed || [])].filter(p => p.kind === 'shortlist');
      body.append(list(shortlist, labels,
        'Heart at least two homes to see shortlist patterns here.',
        'These come from the homes you actually saved — the strongest signal in the app. A pattern needs at least two homes.'));
    } else {
      const suggested = (profile.suggested || []).filter(p => p.kind !== 'shortlist');
      body.append(list(suggested, labels,
        'No filter, theme, layer or tolerance suggestions yet. Ask a few questions in General Chat or House Chat; shortlist patterns appear in the Shortlist tab.',
        'Suggestions are derived from typed query plans, the data layers you use and your shortlist. Nothing is applied until you confirm it.'));
    }
    renderTabs();
    renderFooter();
  }

  function renderTabs() {
    document.querySelectorAll('.prefs-tab').forEach(button => {
      button.classList.toggle('active', button.dataset.ptab === tab);
    });
  }

  function renderFooter() {
    const stats = document.getElementById('prefs-stats');
    if (!stats || !profile) return;
    const s = profile.stats || {};
    stats.textContent = `${s.signals || 0} signal${s.signals === 1 ? '' : 's'} · ${s.sessions || 0} session${s.sessions === 1 ? '' : 's'} · ${(profile.suggested || []).length} suggestion${(profile.suggested || []).length === 1 ? '' : 's'}`;
  }

  function updateBadge(p) {
    const badge = badgeEl();
    if (!badge) return;
    const count = p ? (p.suggested || []).length : 0;
    badge.hidden = count === 0;
    badge.textContent = count > 9 ? '9+' : String(count);
  }

  async function load() {
    profile = await api();
    updateBadge(profile);
    if (tab === 'suggested' && initialTab(profile) === 'shortlist') tab = 'shortlist';
    render();
    return profile;
  }

  async function act(action, key, button) {
    if (busy || !key) return;
    busy = true;
    if (button) button.disabled = true;
    try {
      let next = null;
      if (action === 'confirm') {
        next = await api('/confirm', { method: 'POST', body: JSON.stringify({ preference_key: key }) });
      } else if (action === 'dismiss') {
        next = await api('/dismiss', { method: 'POST', body: JSON.stringify({ preference_key: key }) });
      } else if (action === 'reset') {
        next = await api('/reset', { method: 'POST', body: JSON.stringify({ preference_key: key }) });
      } else if (action === 'forget-fact') {
        next = await api('/fact/' + encodeURIComponent(key), { method: 'DELETE' });
      }
      if (next) {
        profile = next;
        if (action === 'reset') {
          const moved = (next.suggested || []).find(item => item.key === key);
          if (moved) tab = moved.kind === 'shortlist' ? 'shortlist' : 'suggested';
        }
        updateBadge(profile);
        render();
      }
    } catch (error) {
      window.alert('Could not update the preference: ' + error.message);
    } finally {
      busy = false;
      if (button && button.isConnected) button.disabled = false;
    }
  }

  async function refresh() {
    const button = document.getElementById('prefs-refresh');
    if (button) button.disabled = true;
    try {
      profile = await api('/refresh', { method: 'POST', body: JSON.stringify({}) });
      updateBadge(profile);
      render();
    } catch (error) {
      window.alert('Could not re-scan: ' + error.message);
    } finally {
      if (button) button.disabled = false;
    }
  }

  async function forgetAll() {
    if (!window.confirm('Forget your learned preferences, profile facts and evidence? This cannot be undone. Confirmed preferences will be removed too. Saved homes stay, and their shortlist patterns are re-derived as suggestions; remove hearts on the map to clear those.')) return;
    try {
      profile = await api('', { method: 'DELETE', body: JSON.stringify({ include_confirmed: true }) });
      tab = initialTab(profile);
      updateBadge(profile);
      render();
    } catch (error) {
      window.alert('Could not forget preferences: ' + error.message);
    }
  }

  function open() {
    const layer = overlay();
    if (!layer) return;
    layer.hidden = false;
    tab = 'suggested';
    updateAccess();
    render();
    load().catch(error => {
      bodyEl().replaceChildren(empty(loadError(error)));
    });
  }

  function close() {
    const layer = overlay();
    if (layer) layer.hidden = true;
  }

  function bind() {
    if (bound) return;
    bound = true;
    const layer = overlay();
    if (!layer) return;
    document.getElementById('btn-preferences')?.addEventListener('click', open);
    document.getElementById('prefs-close')?.addEventListener('click', close);
    document.getElementById('prefs-refresh')?.addEventListener('click', refresh);
    document.getElementById('prefs-forget')?.addEventListener('click', forgetAll);
    document.getElementById('prefs-token-save')?.addEventListener('click', saveToken);
    document.getElementById('prefs-token-clear')?.addEventListener('click', clearToken);
    document.getElementById('prefs-token')?.addEventListener('keydown', event => {
      if (event.key === 'Enter') {
        event.preventDefault();
        saveToken();
      }
    });
    layer.addEventListener('click', event => { if (event.target === layer) close(); });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !layer.hidden) close();
    });
    document.querySelectorAll('.prefs-tab').forEach(button => {
      button.addEventListener('click', () => {
        tab = button.dataset.ptab || 'suggested';
        render();
      });
    });
    bodyEl()?.addEventListener('click', event => {
      const button = event.target.closest('button[data-action]');
      if (button) act(button.dataset.action, button.dataset.key, button);
    });
  }

  async function refreshBadge() {
    try {
      const current = await api();
      if (!profile || (overlay() && overlay().hidden)) profile = current;
      updateBadge(current);
    } catch (_) {
      /* the badge is optional; a missing API must not disturb the map */
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => { bind(); refreshBadge(); });
  } else {
    bind();
    refreshBadge();
  }

  return { open, close, refresh, refreshBadge };
})();

window.PreferencesUI = PreferencesUI;
