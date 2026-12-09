'use strict';
/* One owner token for the personal API. The token is never put in the HTML:
   the standalone server and the bundled nginx frontend both proxy
   /api/ui-config to the backend, and that endpoint answers a local client only.
   A remote browser can paste the token into the Preferences panel; it is kept
   in sessionStorage for that tab and sent as a bearer header. */
window.AppAuth = (() => {
  const STORAGE_KEY = 'realEstateOwnerToken';
  let pending = null;
  let manual = readStored();

  function readStored() {
    try {
      return sessionStorage.getItem(STORAGE_KEY) || '';
    } catch (_) {
      return '';
    }
  }

  function save(value) {
    const token = String(value || '').trim();
    manual = token;
    try {
      if (token) sessionStorage.setItem(STORAGE_KEY, token);
      else sessionStorage.removeItem(STORAGE_KEY);
    } catch (_) { /* memory only when storage is blocked */ }
    pending = null;
    return token;
  }

  function fetchToken() {
    if (!pending) {
      pending = fetch('/api/ui-config', { cache: 'no-store' })
        .then(response => (response.ok ? response.json() : null))
        .then(config => {
          if (config && config.ownerToken) {
            window.APP_CONFIG = Object.assign(window.APP_CONFIG || {}, config);
            return config.ownerToken;
          }
          return '';
        })
        .catch(() => '');
    }
    return pending;
  }

  async function token() {
    if (manual) return manual;
    const injected = window.APP_CONFIG && window.APP_CONFIG.ownerToken;
    return injected || fetchToken();
  }

  async function headers(extra) {
    const value = await token();
    const out = Object.assign({}, extra || {});
    if (value) out.Authorization = 'Bearer ' + value;
    return out;
  }

  function setToken(value) {
    return save(value);
  }

  function clearToken() {
    return save('');
  }

  function hasManualToken() {
    return Boolean(manual);
  }

  return { token, headers, setToken, clearToken, hasManualToken };
})();
