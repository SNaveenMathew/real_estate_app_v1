/* ── App state ───────────────────────────────────────────────────────── */
const state = {
  selectedHouseId: null,
  houseChatHistory: {},   // {house_id: [{role, content}]}
  generalChatHistory: [],
  markers: {},            // {house_id: L.Marker}
};

/* ── Stable browser session id ──────────────────────────────────────────
   Sent with each chat turn so the server-side session memory and the
   preference layer can treat one browser's conversation as one session.
   It is a context key, not an identity or an authorization token. */
function getSessionId() {
  try {
    const key = 'rei_session_id';
    let id = localStorage.getItem(key);
    if (!id) {
      id = (window.crypto && typeof crypto.randomUUID === 'function')
        ? crypto.randomUUID()
        : 'sess-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 10);
      localStorage.setItem(key, id);
    }
    return id;
  } catch (_) {
    return null;
  }
}

/* ── Map init ────────────────────────────────────────────────────────── */
const map = L.map('map', { zoomControl: true }).setView([37.09, -95.71], 5);

function cartoTileUrl() {
  const url = 'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png';
  const apiKey =
    document.querySelector('meta[name="carto-api-key"]')?.getAttribute('content') ||
    window.APP_CONFIG?.cartoApiKey;
  return apiKey ? `${url}?key=${encodeURIComponent(apiKey)}` : url;
}

L.tileLayer(cartoTileUrl(), {
  attribution: '© OpenStreetMap contributors © CARTO',
  subdomains: 'abcd', maxZoom: 19,
}).addTo(map);

/* ── Cluster group — created once, added to map ──────────────────────── */
const clusterGroup = L.markerClusterGroup({
  // Show individual markers once zoomed in enough to see streets
  disableClusteringAtZoom: 15,

  // Cluster appearance: match the app's dark navy palette
  iconCreateFunction(cluster) {
    const count = cluster.getChildCount();
    // Pick size bucket
    let size = 'small';
    if (count >= 100) size = 'large';
    else if (count >= 10) size = 'medium';
    return L.divIcon({
      html: `<div class="cluster-icon cluster-${size}"><span>${count}</span></div>`,
      className: '',
      iconSize: L.point(40, 40),
    });
  },

  // Smooth spider-out animation when two markers overlap exactly
  spiderfyOnMaxZoom: true,
  showCoverageOnHover: false,
  zoomToBoundsOnClick: true,

  // Performance: chunk-render large datasets without blocking the UI
  chunkedLoading: true,
});
map.addLayer(clusterGroup);

/* ── Marker helpers ──────────────────────────────────────────────────── */
function statusClass(status) {
  if (!status) return 'default';
  const s = status.toLowerCase();
  if (s.includes('active')) return 'active';
  if (s.includes('pending')) return 'pending';
  if (s.includes('contingent')) return 'contingent';
  if (s.includes('pre')) return 'pre';
  return 'default';
}

function makeIcon(status, selected = false, isFavorite = false, houseId = null) {
  const sc = statusClass(status);
  // Commute layer (static/commute.js): a minutes chip on the marker; houses over the limit fade.
  const chip = (houseId && typeof CommuteUI !== 'undefined') ? CommuteUI.badgeHtml(houseId) : '';
  const dim = (houseId && typeof CommuteUI !== 'undefined') ? CommuteUI.dimClass(houseId) : '';
  if (isFavorite) {
    const selCls = selected ? ' selected' : '';
    return L.divIcon({
      html: `<div class="marker-wrap${dim}"><div class="marker-heart ${sc}${selCls}">♥</div>${chip}</div>`,
      className: '', iconSize: [30, 28], iconAnchor: [15, 28],
    });
  }
  const cls = `marker-pin ${sc}${selected ? ' marker-selected' : ''}`;
  return L.divIcon({
    html: `<div class="marker-wrap${dim}"><div class="${cls}"></div>${chip}</div>`,
    className: '', iconSize: [30, 30], iconAnchor: [15, 30],
  });
}

/* ── Owner token for the personal routes ────────────────────────────── */
async function ownerHeaders(extra) {
  return window.AppAuth ? window.AppAuth.headers(extra) : Object.assign({}, extra || {});
}

/* ── Load houses ─────────────────────────────────────────────────────── */
async function loadHouses() {
  const resp = await fetch('/api/houses', { headers: await ownerHeaders() });
  if (!resp.ok) throw new Error(`${resp.status} ${resp.statusText}`);
  const geojson = await resp.json();

  if (!geojson.features || geojson.features.length === 0) {
    document.getElementById('stats-badge').textContent = '0 houses loaded';
    return;
  }

  const bounds = [];
  const layersToAdd = [];

  geojson.features.forEach(f => {
    const p = f.properties;
    const [lon, lat] = f.geometry.coordinates;
    const marker = L.marker([lat, lon], { icon: makeIcon(p.status, false, p.is_favorite, p.house_id) });

    marker.on('click', () => selectHouse(p.house_id));
    marker.bindTooltip(p.address || p.house_id, { direction: 'top', offset: [0, -20] });

    // Store for later (selectHouse needs to update the icon)
    state.markers[p.house_id] = { marker, props: p };
    layersToAdd.push(marker);
    bounds.push([lat, lon]);
  });

  // Add all markers to the cluster group in one call (much faster than one-by-one)
  clusterGroup.addLayers(layersToAdd);

  if (bounds.length > 0) map.fitBounds(bounds, { padding: [40, 40] });

  updateStatsBadge();
}

async function updateStatsBadge() {
  try {
    const resp = await fetch('/api/stats', { headers: await ownerHeaders() });
    if (!resp.ok) throw new Error(`${resp.status} ${resp.statusText}`);
    const s = await resp.json();
    document.getElementById('stats-badge').textContent =
      `${s.houses} houses · ${s.nri_tracts.toLocaleString()} NRI tracts · ${s.vector_documents} docs`;
  } catch {
    document.getElementById('stats-badge').textContent = 'Stats unavailable';
  }
}

/* ── Select house ─────────────────────────────────────────────────────── */
async function selectHouse(houseId) {
  // Deselect old
  if (state.selectedHouseId && state.markers[state.selectedHouseId]) {
    const { marker, props } = state.markers[state.selectedHouseId];
    marker.setIcon(makeIcon(props.status, false, props.is_favorite, state.selectedHouseId));
  }

  state.selectedHouseId = houseId;
  const { marker, props } = state.markers[houseId];
  marker.setIcon(makeIcon(props.status, true, props.is_favorite, houseId));

  openSidebar();
  document.getElementById('house-title').textContent = props.address || houseId;

  // Switch to details tab
  switchTab('details');
  if (typeof CommuteUI !== 'undefined') CommuteUI.onHouseSelected(houseId);

  // Load full details
  try {
    const resp = await fetch(`/api/house/${houseId}`, { headers: await ownerHeaders() });
    const data = await resp.json();
    renderDetails(data.house, data.nri);
    renderRisk(data.nri);
    renderPhotos(data.documents || []);
    renderHistory(data.history || []);

    // Update favorite button
    const favBtn = document.getElementById('btn-favorite');
    const isFav = data.house.is_favorite;
    favBtn.textContent = isFav ? '♥' : '♡';
    favBtn.className = `btn-favorite ${isFav ? 'active' : 'inactive'}`;
  } catch (e) {
    document.getElementById('house-details-content').innerHTML =
      `<p style="color:red">Error loading house: ${e.message}</p>`;
  }

  // Load description separately
  try {
    const descResp = await fetch(`/api/house/${houseId}/description`, { headers: await ownerHeaders() });
    const descData = await descResp.json();
    renderDescription(descData.description);
  } catch (e) {
    renderDescription(null);
  }

  // Init chat if needed
  if (!state.houseChatHistory[houseId]) {
    state.houseChatHistory[houseId] = [];
    renderHouseChat([]);
    appendMsg('house', 'assistant', 'How can I help you with this property? I can estimate a price, explain the risk profile, or answer questions about what you\'ve shared.');
  } else {
    renderHouseChat(state.houseChatHistory[houseId]);
  }
}

/* ── Render details ──────────────────────────────────────────────────── */
function fmt$(n) { return n != null ? '$' + Number(n).toLocaleString() : '—'; }
function fmtN(n, suffix = '') { return n != null ? Number(n).toLocaleString() + suffix : '—'; }

function statusBadge(status) {
  const colors = {
    active: '#4f8ef7', pending: '#f59e0b', contingent: '#8b5cf6',
    pre: '#10b981', default: '#6b7280',
  };
  const cls = statusClass(status);
  return `<span class="status-badge" style="background:${colors[cls]}20;color:${colors[cls]}">${status || 'Unknown'}</span>`;
}

function scoreColor(score) {
  if (score == null) return '#e0e0e0';
  if (score >= 70) return '#10b981';
  if (score >= 50) return '#f59e0b';
  return '#ef4444';
}

function renderDetails(h, nri) {
  const el = document.getElementById('house-details-content');
  if (!h) { el.innerHTML = '<p>No details available.</p>'; return; }

  const riskColor = nri ? ratingColor(nri.risk_ratng) : '#e0e0e0';

  el.innerHTML = `
    <div class="detail-grid">
      <div class="detail-card full">
        <div class="label">Status</div>
        <div>${statusBadge(h.status)}</div>
        ${h.address ? `<div style="font-size:12px;color:#666;margin-top:4px">${h.address}, ${h.city || ''}, ${h.state || ''} ${h.zip || ''}</div>` : ''}
      </div>
      <div class="detail-card">
        <div class="label">List Price</div>
        <div class="value">${fmt$(h.price)}</div>
      </div>
      <div class="detail-card">
        <div class="label">Price/sqft</div>
        <div class="value">${h.price && h.sqft ? '$' + (h.price / h.sqft).toFixed(0) : '—'}</div>
      </div>
      <div class="detail-card">
        <div class="label">Beds / Baths</div>
        <div class="value">${fmtN(h.beds)} / ${fmtN(h.baths)}</div>
      </div>
      <div class="detail-card">
        <div class="label">Sq Ft</div>
        <div class="value">${fmtN(h.sqft)}</div>
      </div>
      <div class="detail-card">
        <div class="label">Year Built</div>
        <div class="value">${h.year_built || '—'}</div>
      </div>
      <div class="detail-card">
        <div class="label">HOA/mo</div>
        <div class="value">${h.hoa_fee ? fmt$(h.hoa_fee) : 'None'}</div>
      </div>
      ${nri ? `
      <div class="detail-card">
        <div class="label">NRI Risk</div>
        <div class="value" style="color:${riskColor}">${nri.risk_ratng || '—'}</div>
      </div>
      <div class="detail-card">
        <div class="label">Exp. Annual Loss</div>
        <div class="value">${nri.eal_valt ? fmt$(nri.eal_valt) : '—'}</div>
      </div>
      ` : ''}
      <div class="detail-card full">
        <div class="label">Livability Scores</div>
        <div class="score-row">
          ${scoreChip(h.walk_score, 'Walk')}
          ${scoreChip(h.bike_score, 'Bike')}
          ${scoreChip(h.transit_score, 'Transit')}
        </div>
      </div>
      ${h.tract_fips ? `
      <div class="detail-card full">
        <div class="label">Census Tract</div>
        <div style="font-size:12px;color:#666">${h.tract_fips}</div>
      </div>` : ''}
    </div>
  `;
}

function scoreChip(score, label) {
  const bg = scoreColor(score);
  return `<div class="score-pill" style="background:${bg}20;color:${bg}">
    ${score != null ? score : '—'}
    <span class="score-label">${label}</span>
  </div>`;
}

/* ── Render history table ────────────────────────────────────────────── */
function renderHistory(history) {
  // Find or create history section inside tab-details
  let section = document.getElementById('history-section');
  if (!section) {
    section = document.createElement('div');
    section.id = 'history-section';
    section.style.cssText = 'margin-top:16px';
    document.getElementById('house-details-content').after(section);
  }

  if (!history || history.length === 0) {
    section.innerHTML = '';
    return;
  }

  const rows = history.map(h => {
    const date = h.snapshot_date || '—';
    const type = h.source_type === 'sold' ? '🏷 Sold' : '📋 Listed';
    const stat = h.status || '—';
    const price = h.price ? `$${Number(h.price).toLocaleString()}` : '—';
    const beds = h.beds ? `${h.beds}bd` : '';
    const baths = h.baths ? `${h.baths}ba` : '';
    const sqft = h.sqft ? `${Number(h.sqft).toLocaleString()} sf` : '';
    const details = [beds, baths, sqft].filter(Boolean).join(' / ') || '—';
    const src = h.source_file || '—';

    // Color the type badge
    const badgeColor = h.source_type === 'sold' ? '#10b981' : '#4f8ef7';
    return `
      <tr>
        <td>${date}</td>
        <td><span style="background:${badgeColor}20;color:${badgeColor};
                         padding:2px 6px;border-radius:4px;font-size:11px;
                         font-weight:700">${type}</span></td>
        <td>${stat}</td>
        <td style="font-weight:600">${price}</td>
        <td style="color:#666">${details}</td>
      </tr>`;
  }).join('');

  section.innerHTML = `
    <div style="font-size:11px;font-weight:700;text-transform:uppercase;
                letter-spacing:.5px;color:#888;margin-bottom:8px">
      Price &amp; Status History
    </div>
    <div style="overflow-x:auto">
      <table style="width:100%;border-collapse:collapse;font-size:12px">
        <thead>
          <tr style="background:#f8f9fc;color:#666">
            <th style="padding:6px 8px;text-align:left;border-bottom:1px solid #eee">Date</th>
            <th style="padding:6px 8px;text-align:left;border-bottom:1px solid #eee">Type</th>
            <th style="padding:6px 8px;text-align:left;border-bottom:1px solid #eee">Status</th>
            <th style="padding:6px 8px;text-align:left;border-bottom:1px solid #eee">Price</th>
            <th style="padding:6px 8px;text-align:left;border-bottom:1px solid #eee">Details</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
}

/* ── Render risk ─────────────────────────────────────────────────────── */
const HAZARDS = [
  ['rfld_risks', 'Riverine Flooding'], ['hrcn_risks', 'Hurricane'],
  ['trnd_risks', 'Tornado'], ['wfir_risks', 'Wildfire'],
  ['erqk_risks', 'Earthquake'], ['cfld_risks', 'Coastal Flooding'],
  ['swnd_risks', 'Strong Wind'], ['hail_risks', 'Hail'],
  ['hwav_risks', 'Heat Wave'], ['drgt_risks', 'Drought'],
  ['ltng_risks', 'Lightning'], ['wntw_risks', 'Winter Weather'],
  ['istm_risks', 'Ice Storm'], ['lnds_risks', 'Landslide'],
  ['cwav_risks', 'Cold Wave'], ['tsun_risks', 'Tsunami'],
  ['vlcn_risks', 'Volcanic Activity'], ['avln_risks', 'Avalanche'],
];

function ratingColor(rating) {
  if (!rating) return '#9ca3af';
  const r = rating.toLowerCase();
  if (r.includes('very high')) return '#ef4444';
  if (r.includes('relatively high')) return '#f97316';
  if (r.includes('moderate') || r.includes('medium')) return '#f59e0b';
  if (r.includes('relatively low')) return '#84cc16';
  if (r.includes('very low')) return '#10b981';
  return '#9ca3af';
}

function renderRisk(nri) {
  const el = document.getElementById('risk-content');
  if (!nri) {
    el.innerHTML = '<p style="color:#888;font-size:13px;padding:20px 0">No NRI data for this census tract.<br>Make sure NRI data is loaded and tract FIPS is resolved.</p>';
    return;
  }

  const rc = ratingColor(nri.risk_ratng);
  const hazardBars = HAZARDS
    .filter(([k]) => nri[k] != null && nri[k] > 0)
    .sort((a, b) => (nri[b[0]] || 0) - (nri[a[0]] || 0))
    .map(([k, label]) => {
      const val = nri[k];
      const pct = Math.min(100, val);
      const color = val > 60 ? '#ef4444' : val > 30 ? '#f59e0b' : '#10b981';
      return `<div class="hazard-bar">
        <div class="hazard-name">${label} <span style="float:right;font-weight:700;color:${color}">${val.toFixed(1)}</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${color}"></div></div>
      </div>`;
    }).join('');

  el.innerHTML = `
    <div class="risk-summary">
      <div style="font-size:11px;opacity:.6;text-transform:uppercase;letter-spacing:.5px">Composite Risk Score</div>
      <div class="score-big" style="color:${rc}">${nri.risk_score != null ? nri.risk_score.toFixed(1) : '—'}</div>
      <div class="rating">${nri.risk_ratng || '—'} · ${nri.risk_npctl != null ? nri.risk_npctl.toFixed(0) + 'th percentile' : ''}</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:14px;font-size:12px">
        <div><div style="opacity:.6">Social Vulnerability</div><div style="font-weight:700">${nri.sovi_ratng || '—'}</div></div>
        <div><div style="opacity:.6">Community Resilience</div><div style="font-weight:700">${nri.resl_ratng || '—'}</div></div>
        <div><div style="opacity:.6">Exp. Annual Loss</div><div style="font-weight:700">${nri.eal_valt != null ? '$' + Number(nri.eal_valt).toLocaleString() : '—'}</div></div>
        <div><div style="opacity:.6">County</div><div style="font-weight:700">${nri.county_name || '—'}, ${nri.state_name || ''}</div></div>
      </div>
    </div>
    <div style="font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.5px;color:#888;margin-bottom:10px">
      Hazard Risk Scores (0–100)
    </div>
    ${hazardBars || '<p style="color:#aaa;font-size:13px">No hazard scores available.</p>'}
  `;
}

/* ── Description editor (single description per house) ───────────────── */
function renderDescription(desc) {
  const viewMode = document.getElementById('desc-view-mode');
  const editMode = document.getElementById('desc-edit-mode');
  const descText = document.getElementById('desc-text');
  const descEmpty = document.getElementById('desc-empty');
  const addBtn = document.getElementById('btn-add-desc');
  const descContent = document.getElementById('desc-text-content');

  editMode.style.display = 'none';

  if (desc) {
    descText.style.display = 'block';
    descEmpty.style.display = 'none';
    addBtn.style.display = 'none';
    descContent.textContent = desc.text;
    descContent._docId = desc.id;
  } else {
    descText.style.display = 'none';
    descEmpty.style.display = 'block';
    addBtn.style.display = 'inline-block';
  }
}

function showDescEditMode(currentText = '') {
  document.getElementById('desc-view-mode').style.display = 'none';
  const editMode = document.getElementById('desc-edit-mode');
  editMode.style.display = 'flex';
  document.getElementById('desc-edit-input').value = currentText;
  document.getElementById('desc-edit-input').focus();
}

function hideDescEditMode() {
  document.getElementById('desc-view-mode').style.display = 'block';
  document.getElementById('desc-edit-mode').style.display = 'none';
}

// Edit button
document.getElementById('btn-edit-desc').addEventListener('click', () => {
  const current = document.getElementById('desc-text-content').textContent;
  showDescEditMode(current);
});

// Add button (when no description)
document.getElementById('btn-add-desc').addEventListener('click', () => {
  document.getElementById('desc-empty').style.display = 'none';
  document.getElementById('btn-add-desc').style.display = 'none';
  showDescEditMode('');
});

// Cancel edit
document.getElementById('btn-cancel-desc').addEventListener('click', hideDescEditMode);

// Save description
document.getElementById('btn-save-desc').addEventListener('click', async () => {
  if (!state.selectedHouseId) return;
  const text = document.getElementById('desc-edit-input').value.trim();
  if (!text) return;
  try {
    await fetch(`/api/house/${state.selectedHouseId}/description`, {
      method: 'PUT',
      headers: await ownerHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ text, doc_type: 'description' }),
    });
    const resp = await fetch(`/api/house/${state.selectedHouseId}/description`, { headers: await ownerHeaders() });
    const data = await resp.json();
    renderDescription(data.description);
    hideDescEditMode();
    updateStatsBadge();
  } catch (e) { alert('Save failed: ' + e.message); }
});

// Delete description
document.getElementById('btn-delete-desc').addEventListener('click', async () => {
  if (!state.selectedHouseId) return;
  if (!confirm('Delete the saved description?')) return;
  try {
    await fetch(`/api/house/${state.selectedHouseId}/description`, { method: 'DELETE', headers: await ownerHeaders() });
    renderDescription(null);
    updateStatsBadge();
  } catch (e) { alert('Delete failed: ' + e.message); }
});

/* ── Photos rendering ────────────────────────────────────────────────── */
function renderPhotos(docs) {
  const el = document.getElementById('photos-content');
  if (!el) return;
  const photos = (docs || []).filter(d => d.metadata?.doc_type === 'photo');
  if (!photos.length) {
    el.innerHTML = '<p class="no-desc">No photos uploaded yet.</p>';
    return;
  }
  el.innerHTML = photos.map(d => `
    <div class="doc-item">
      <div class="doc-type">photo</div>
      <div class="doc-text">${d.text.substring(0, 120)}${d.text.length > 120 ? '...' : ''}</div>
    </div>
  `).join('');
}

/* ── Tabs ────────────────────────────────────────────────────────────── */
function switchTab(name) {
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === name));
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.toggle('active', p.id === `tab-${name}`));
}

document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => switchTab(tab.dataset.tab));
});

/* ── Favorite toggle ─────────────────────────────────────────────────── */
document.getElementById('btn-favorite').addEventListener('click', async () => {
  if (!state.selectedHouseId) return;
  try {
    const resp = await fetch(`/api/house/${state.selectedHouseId}/favorite`, { method: 'POST', headers: await ownerHeaders() });
    const data = await resp.json();
    const isFav = data.is_favorite;

    // Update button
    const favBtn = document.getElementById('btn-favorite');
    favBtn.textContent = isFav ? '♥' : '♡';
    favBtn.className = `btn-favorite ${isFav ? 'active' : 'inactive'}`;

    // Update stored props and re-render marker
    const entry = state.markers[state.selectedHouseId];
    if (entry) {
      entry.props.is_favorite = isFav;
      entry.marker.setIcon(makeIcon(entry.props.status, true, isFav, state.selectedHouseId));
    }
  } catch (e) { alert('Could not update favorite: ' + e.message); }
});

/* ── Sidebar ─────────────────────────────────────────────────────────── */
function openSidebar() {
  const sb = document.getElementById('sidebar');
  if (!sb) return;
  sb.classList.add('open');
  const edgeBtn = document.getElementById('sidebar-edge-toggle');
  if (edgeBtn) {
    edgeBtn.classList.add('sidebar-open');
    edgeBtn.setAttribute('title', 'Collapse sidebar');
    const arrow = edgeBtn.querySelector('.edge-arrow');
    if (arrow) arrow.textContent = '▶';
    const label = edgeBtn.querySelector('.edge-label');
    if (label) label.textContent = 'Close';
  }
  const topBtn = document.getElementById('btn-toggle-sidebar');
  if (topBtn) {
    topBtn.classList.add('active');
    topBtn.setAttribute('aria-expanded', 'true');
  }
  setTimeout(() => { if (window.map) map.invalidateSize(); }, 320);
}

function closeSidebar() {
  const sb = document.getElementById('sidebar');
  if (!sb) return;
  sb.classList.remove('open');
  const edgeBtn = document.getElementById('sidebar-edge-toggle');
  if (edgeBtn) {
    edgeBtn.classList.remove('sidebar-open');
    edgeBtn.setAttribute('title', 'Expand House Details sidebar');
    const arrow = edgeBtn.querySelector('.edge-arrow');
    if (arrow) arrow.textContent = '◀';
    const label = edgeBtn.querySelector('.edge-label');
    if (label) label.textContent = 'House Details';
  }
  const topBtn = document.getElementById('btn-toggle-sidebar');
  if (topBtn) {
    topBtn.classList.remove('active');
    topBtn.setAttribute('aria-expanded', 'false');
  }
  setTimeout(() => { if (window.map) map.invalidateSize(); }, 320);
}

function toggleSidebar() {
  const sb = document.getElementById('sidebar');
  if (sb && sb.classList.contains('open')) {
    closeSidebar();
  } else {
    openSidebar();
  }
}

const btnCloseSidebar = document.getElementById('btn-close-sidebar');
if (btnCloseSidebar) btnCloseSidebar.addEventListener('click', closeSidebar);
const btnEdgeToggle = document.getElementById('sidebar-edge-toggle');
if (btnEdgeToggle) btnEdgeToggle.addEventListener('click', toggleSidebar);
const btnTopbarToggle = document.getElementById('btn-toggle-sidebar');
if (btnTopbarToggle) btnTopbarToggle.addEventListener('click', toggleSidebar);

const sidebarEl = document.getElementById('sidebar');
if (sidebarEl) {
  sidebarEl.addEventListener('transitionend', () => {
    if (window.map) map.invalidateSize();
  });
}

/* ── House chat ──────────────────────────────────────────────────────── */
function renderHouseChat(history) {
  const el = document.getElementById('house-chat-messages');
  el.innerHTML = '';
  history.forEach(h => appendMsg('house', h.role, h.content, h.trace_url));
}

function appendMsg(ctx, role, content, traceUrl = null) {
  const containerId = ctx === 'house' ? 'house-chat-messages' : 'general-chat-messages';
  const el = document.getElementById(containerId);
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  const rawContent = content == null ? 'The assistant returned no response.' : String(content);
  // Model output is untrusted: markdown -> HTML -> whitelist sanitiser, then the DOM. The
  // variable used to be called safeContent and was handed to innerHTML unescaped.
  const html = typeof marked !== 'undefined' ? marked.parse(rawContent) : rawContent;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  if (typeof sanitizeHtml === 'function') {
    bubble.innerHTML = sanitizeHtml(html);
  } else {
    bubble.textContent = rawContent;          // no sanitiser loaded: show the text, never the HTML
  }
  div.appendChild(bubble);
  if (role === 'assistant') {
    const actions = document.createElement('div');
    actions.className = 'msg-actions';
    actions.style.display = 'flex';
    actions.style.gap = '6px';
    actions.style.marginTop = '4px';

    const thinkBtn = document.createElement('button');
    thinkBtn.type = 'button';
    thinkBtn.className = 'chat-thinking-tag';
    thinkBtn.innerHTML = '<span>🧠</span> <span>Thinking Process</span>';
    thinkBtn.title = 'View LLM thinking process in side panel';
    thinkBtn.addEventListener('click', () => {
      if (typeof ThinkingUI !== 'undefined') ThinkingUI.open();
    });
    actions.appendChild(thinkBtn);

    if (traceUrl) {
      const traceBtn = document.createElement('button');
      traceBtn.type = 'button';
      traceBtn.className = 'btn-trace';
      traceBtn.textContent = 'Trace';
      traceBtn.title = 'Open this response trace in Arize Phoenix';
      traceBtn.addEventListener('click', () => {
        window.open(String(traceUrl), '_blank', 'noopener,noreferrer');
      });
      actions.appendChild(traceBtn);
    }
    div.appendChild(actions);
  }
  el.appendChild(div);
  el.scrollTop = el.scrollHeight;
  return div;
}

function appendTyping(ctx) {
  const containerId = ctx === 'house' ? 'house-chat-messages' : 'general-chat-messages';
  const el = document.getElementById(containerId);
  const div = document.createElement('div');
  div.className = 'msg assistant typing';
  div.innerHTML = `
    <div class="bubble">
      <div style="display:flex;align-items:center;gap:8px;">
        <span class="thinking-spinner" style="color:#2563eb;animation:pulse-bullet 1.2s infinite ease-in-out;">●</span>
        <span>Thinking…</span>
        <button type="button" class="chat-thinking-tag" style="margin:0;padding:2px 6px;font-size:11px;" onclick="if(typeof ThinkingUI !== 'undefined') ThinkingUI.open()">View steps</button>
      </div>
    </div>
  `;
  el.appendChild(div);
  el.scrollTop = el.scrollHeight;
  return div;
}

async function sendHouseMessage() {
  const input = document.getElementById('house-chat-input');
  const msg = input.value.trim();
  if (!msg || !state.selectedHouseId) return;

  input.value = '';
  const sendBtn = document.getElementById('house-chat-send');
  sendBtn.disabled = true;

  const turnId = 'turn_' + Date.now() + '_' + Math.random().toString(36).slice(2, 8);
  if (typeof ThinkingUI !== 'undefined') {
    ThinkingUI.startTurn(turnId);
  }

  // Switch to chat tab
  switchTab('chat');
  appendMsg('house', 'user', msg);
  const typing = appendTyping('house');

  try {
    const history = state.houseChatHistory[state.selectedHouseId] || [];
    const resp = await fetch(`/api/house/${state.selectedHouseId}/chat`, {
      method: 'POST',
      headers: await ownerHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ message: msg, history, turn_id: turnId, session_id: getSessionId() }),
    });
    const data = await resp.json();
    typing.remove();
    const assistantMsg = appendMsg('house', 'assistant', data.reply, data.trace_url || null);
    renderArtifactsInChat(assistantMsg, data.artifacts);
    state.houseChatHistory[state.selectedHouseId] = data.history;
    if (typeof ThinkingUI !== 'undefined') {
      ThinkingUI.finishTurn(turnId, true);
    }

    // Refresh description display if auto-saved
    if (data.auto_saved) {
      const descResp = await fetch(`/api/house/${state.selectedHouseId}/description`, { headers: await ownerHeaders() });
      const descData = await descResp.json();
      renderDescription(descData.description);
      updateStatsBadge();
    }
  } catch (e) {
    typing.remove();
    appendMsg('house', 'assistant', `Error: ${e.message}`);
    if (typeof ThinkingUI !== 'undefined') {
      ThinkingUI.finishTurn(turnId, false);
    }
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

document.getElementById('house-chat-send').addEventListener('click', sendHouseMessage);
document.getElementById('house-chat-input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendHouseMessage(); }
});

/* ── Photo upload ────────────────────────────────────────────────────── */
document.getElementById('btn-upload-photo').addEventListener('click', async () => {
  const fileInput = document.getElementById('photo-input');
  const caption = document.getElementById('photo-caption').value;
  if (!fileInput.files[0] || !state.selectedHouseId) return;

  const formData = new FormData();
  formData.append('file', fileInput.files[0]);
  formData.append('caption', caption);

  try {
    await fetch(`/api/house/${state.selectedHouseId}/photo`, {
      method: 'POST', body: formData, headers: await ownerHeaders(),
    });
    fileInput.value = '';
    document.getElementById('photo-caption').value = '';
    // Refresh photos
    const detailResp = await fetch(`/api/house/${state.selectedHouseId}`, { headers: await ownerHeaders() });
    const detailData = await detailResp.json();
    renderPhotos(detailData.documents || []);
  } catch (e) {
    alert('Upload error: ' + e.message);
  }
});

/* ── General chat ────────────────────────────────────────────────────── */
function openGeneralChat() {
  openSidebar();
  // Update sidebar title when no house is selected
  const titleEl = document.getElementById('house-title');
  if (titleEl && !state.selectedHouseId) titleEl.textContent = 'General Chat';
  switchTab('general-chat');
  const input = document.getElementById('general-chat-input');
  if (input) setTimeout(() => input.focus(), 320);
}

document.getElementById('btn-general-chat').addEventListener('click', openGeneralChat);


function bikeRouteBearing(a, b) {
  const [lat1, lon1] = a.map(Number);
  const [lat2, lon2] = b.map(Number);
  const p1 = lat1 * Math.PI / 180, p2 = lat2 * Math.PI / 180;
  const dl = (lon2 - lon1) * Math.PI / 180;
  const y = Math.sin(dl) * Math.cos(p2);
  const x = Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dl);
  return (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
}

function injectBikeChatStyles() {
  if (document.getElementById('bike-route-chat-style')) return;
  const style = document.createElement('style');
  style.id = 'bike-route-chat-style';
  style.textContent = `
    .bike-route-direction-chevron span {
      display:block;width:0;height:0;margin:2px;
      border-top:7px solid transparent;border-bottom:7px solid transparent;
      border-left:11px solid #1d4ed8;filter: drop-shadow(0 0 1px #fff);
    }
    .bike-route-start-dot,.bike-route-end-dot {
      width:14px;height:14px;border-radius:50%;
      border:2px solid #fff;box-shadow:0 1px 3px rgba(0,0,0,.35);
    }
    .bike-route-start-dot { background:#16a34a; }
    .bike-route-end-dot { background:#dc2626; }
    .bike-analysis-start-dot { background:#16a34a; }
    .bike-analysis-end-dot { background:#dc2626; }
    .bike-crime-legend { display:flex; flex-wrap:wrap; gap:8px; margin-top:7px; font-size:11px; }
    .bike-crime-legend span { display:inline-flex; align-items:center; gap:4px; }
    .bike-crime-legend i { width:14px; height:8px; border-radius:2px; display:inline-block; border:1px solid rgba(0,0,0,.15); }
    .bike-analysis-stats { display:flex; flex-wrap:wrap; gap:6px; margin:0 0 7px; }
    .bike-analysis-stat { background:#f3f4f6; border:1px solid #e5e7eb; border-radius:999px; padding:2px 7px; font-size:10px; color:#374151; }
    .bike-analysis-note { margin:0 0 7px; font-size:10px; color:#6b7280; }
  `;
  document.head.appendChild(style);
}

function makeEmbeddedLeafletMap(container, center = [40.4406, -80.0018]) {
  const m = L.map(container, {
    zoomControl: true,
    attributionControl: true,
    scrollWheelZoom: false,
  }).setView(center, 13);
  L.tileLayer(cartoTileUrl(), {
    attribution: '© OpenStreetMap contributors © CARTO',
    subdomains: 'abcd',
    maxZoom: 19,
  }).addTo(m);
  return m;
}

function addBikeEndpointMarkers(mapObj, start, end) {
  const point = (p) => {
    if (!p) return null;
    const lat = Number(p.lat), lon = Number(p.lon);
    return Number.isFinite(lat) && Number.isFinite(lon) ? [lat, lon] : null;
  };
  const a = point(start), b = point(end);
  if (a) {
    L.marker(a, {
      icon: L.divIcon({ className: 'bike-route-endpoint', html: '<div class="bike-analysis-start-dot bike-route-start-dot"></div>', iconSize: [16, 16], iconAnchor: [8, 8] }),
    }).addTo(mapObj).bindTooltip('Source', { permanent: false });
  }
  if (b) {
    L.marker(b, {
      icon: L.divIcon({ className: 'bike-route-endpoint', html: '<div class="bike-analysis-end-dot bike-route-end-dot"></div>', iconSize: [16, 16], iconAnchor: [8, 8] }),
    }).addTo(mapObj).bindTooltip('Destination', { permanent: false });
  }
  return { a, b };
}

function renderBikeCrimeAnalysisInChat(messageEl, analysis) {
  injectBikeChatStyles();
  const wrapper = document.createElement('div');
  wrapper.className = 'bike-route-result';
  const crimeMeta = analysis?.crime_avoidance || {};
  const hotspotCount = Number(crimeMeta.visual_hotspot_cells ?? crimeMeta.hotspot_cells ?? 0);
  const blockedCount = Number(crimeMeta.blocked_edges ?? 0);
  const blockedSegmentCount = Number(crimeMeta.blocked_segments ?? crimeMeta.visual_blocked_edges ?? 0);
  const percentile = Number(crimeMeta.percentile || 90);
  const remaining = Array.isArray(analysis?.filtered_bike_network?.features) ? analysis.filtered_bike_network.features.length : 0;
  wrapper.innerHTML = `
    <div class="bike-route-result-header">
      <strong>Intermediate: crime filter applied to BikePGH</strong>
      <span>top ${Math.max(1, Math.round(100 - percentile))}% density cells excluded</span>
    </div>
    <div class="bike-analysis-stats">
      <span class="bike-analysis-stat">${hotspotCount.toLocaleString()} hotspot cells shown</span>
      <span class="bike-analysis-stat">${blockedCount.toLocaleString()} BikePGH edges removed</span>
      <span class="bike-analysis-stat">${remaining.toLocaleString()} network segments shown</span>
    </div>
    <div class="bike-analysis-note">Crime density is shown as a continuous heatmap using the same normalized score that drives routing. When a logical BikePGH segment between two junctions intersects a buffered top-percentile crime hotspot, the entire segment is removed; clean segments remain unfiltered.</div>
    <div class="bike-route-chat-map"></div>
    <div class="bike-route-legend"></div>
  `;
  messageEl.querySelector('.bubble')?.appendChild(wrapper);

  const mapEl = wrapper.querySelector('.bike-route-chat-map');
  const analysisMap = makeEmbeddedLeafletMap(mapEl);
  const density = Array.isArray(analysis?.crime_density) ? analysis.crime_density : [];

  // Render crime density using the same continuous Leaflet.heat visualization
  // used by the main Crime layer. The route filter still uses the shared
  // combined crime-density score on the backend; this is only the visual
  // rendering of the exact same normalized intensity used by routing.
  const heatPoints = [];
  for (const cell of density) {
    const lat = Number(cell.lat), lon = Number(cell.lon);
    const weight = Number(cell.intensity) || 0;
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || weight <= 0) continue;
    heatPoints.push([lat, lon, weight]);
  }
  if (typeof L.heatLayer === 'function' && heatPoints.length) {
    L.heatLayer(heatPoints, {
      radius: 24,
      blur: 28,
      maxZoom: 15,
      max: 1.0,
      gradient: { 0.2: '#3b82f6', 0.4: '#eab308', 0.65: '#f97316', 1.0: '#ef4444' },
    }).addTo(analysisMap);
  } else if (heatPoints.length) {
    console.warn('leaflet.heat did not load for the bike/crime analysis map.');
  }

  const blocked = analysis?.blocked_bike_network?.features || [];
  const blockedLayer = L.featureGroup().addTo(analysisMap);
  for (const feature of blocked) {
    const coords = feature?.geometry?.coordinates;
    if (!Array.isArray(coords) || coords.length < 2) continue;
    const pts = coords.map(([lon, lat]) => [Number(lat), Number(lon)])
      .filter(([lat, lon]) => Number.isFinite(lat) && Number.isFinite(lon));
    if (pts.length < 2) continue;
    L.polyline(pts, { color: '#f97316', weight: 4, opacity: 0.78, dashArray: '7 6', lineCap: 'round', lineJoin: 'round' }).addTo(blockedLayer);
  }

  const network = analysis?.filtered_bike_network?.features || [];
  const networkLayer = L.featureGroup().addTo(analysisMap);
  for (const feature of network) {
    const coords = feature?.geometry?.coordinates;
    if (!Array.isArray(coords) || coords.length < 2) continue;
    const pts = coords.map(([lon, lat]) => [Number(lat), Number(lon)])
      .filter(([lat, lon]) => Number.isFinite(lat) && Number.isFinite(lon));
    if (pts.length < 2) continue;
    L.polyline(pts, { color: '#334155', weight: 2.8, opacity: 0.85, lineCap: 'round', lineJoin: 'round' }).addTo(networkLayer);
  }

  const { a, b } = addBikeEndpointMarkers(analysisMap, analysis.start, analysis.end);
  const bounds = L.latLngBounds([]);
  const corridor = analysis?.corridor_bbox;
  if (corridor) {
    bounds.extend([corridor.south, corridor.west]);
    bounds.extend([corridor.north, corridor.east]);
  }
  if (a) bounds.extend(a);
  if (b) bounds.extend(b);
  if (bounds.isValid()) analysisMap.fitBounds(bounds, { padding: [16, 16], maxZoom: 15 });

  const legend = wrapper.querySelector('.bike-route-legend');
  legend.innerHTML = `
    <div class="bike-route-legend-title">How to read this step</div>
    <span><i style="background:linear-gradient(90deg,#3b82f6,#eab308,#f97316,#ef4444)"></i>Continuous crime density (blue → red)</span>
    <span><i style="background:#f97316"></i>BikePGH paths removed by crime filter</span>
    <span><i style="background:#334155"></i>BikePGH paths remaining after segment filtering</span>
    <span><i style="background:#16a34a"></i>Source</span>
    <span><i style="background:#dc2626"></i>Destination</span>
  `;
  setTimeout(() => analysisMap.invalidateSize(), 100);
}

function renderBikeFinalRouteInChat(messageEl, vis) {
  injectBikeChatStyles();
  const isTransit = vis.map_kind === 'transit_route';
  const wrapper = document.createElement('div');
  wrapper.className = 'bike-route-result';
  const transfersText = isTransit && vis.transfers != null ? ` · ${vis.transfers} transfer${vis.transfers === 1 ? '' : 's'}` : '';
  wrapper.innerHTML = `
    <div class="bike-route-result-header">
      <strong>${isTransit ? 'Final transit route' : 'Final bike route'}</strong>
      <span>${Number(vis.distance_miles || 0).toFixed(1)} mi · ${Number(vis.duration_minutes || 0).toFixed(0)} min estimate${transfersText}</span>
    </div>
    <div class="bike-route-chat-map"></div>
    <div class="bike-route-legend"></div>
  `;
  messageEl.querySelector('.bubble')?.appendChild(wrapper);

  const mapEl = wrapper.querySelector('.bike-route-chat-map');
  const routeMap = makeEmbeddedLeafletMap(mapEl);
  const asLatLon = (p) => {
    if (!Array.isArray(p) || p.length < 2) return null;
    const lat = Number(p[0]), lon = Number(p[1]);
    return Number.isFinite(lat) && Number.isFinite(lon) ? [lat, lon] : null;
  };
  const routeCoords = (vis.route_shape || []).map(asLatLon).filter(Boolean);
  if (routeCoords.length < 2) {
    wrapper.querySelector('.bike-route-legend').textContent = 'Route found, but no valid route geometry was returned.';
    return;
  }

  L.polyline(routeCoords, { color: '#fff', weight: 9, opacity: .95, lineCap: 'round', lineJoin: 'round' }).addTo(routeMap);
  L.polyline(routeCoords, { color: '#1d4ed8', weight: 5, opacity: .92, lineCap: 'round', lineJoin: 'round' }).addTo(routeMap);

  const features = Array.isArray(vis.used_infrastructure?.features) ? vis.used_infrastructure.features : [];
  const routeLayer = L.featureGroup().addTo(routeMap);
  for (const feature of features) {
    const coords = feature?.geometry?.coordinates;
    if (!Array.isArray(coords)) continue;
    const pts = coords.map(([lon, lat]) => [Number(lat), Number(lon)])
      .filter(([lat, lon]) => Number.isFinite(lat) && Number.isFinite(lon));
    if (pts.length < 2) continue;
    L.polyline(pts, {
      color: feature?.properties?.color || '#666', weight: 6, opacity: .98,
      lineCap: 'round', lineJoin: 'round'
    }).addTo(routeLayer);
  }

  const start = vis.start || null, end = vis.end || null;
  addBikeEndpointMarkers(routeMap, start, end);

  const arrowCount = Math.min(5, Math.max(2, Math.floor(routeCoords.length / 40)));
  for (let k = 1; k <= arrowCount; k++) {
    const idx = Math.max(1, Math.min(routeCoords.length - 2, Math.round(k * (routeCoords.length - 1) / (arrowCount + 1))));
    const a = routeCoords[Math.max(0, idx - 2)], b = routeCoords[Math.min(routeCoords.length - 1, idx + 2)];
    const bearing = bikeRouteBearing(a, b);
    const marker = L.marker(routeCoords[idx], {
      icon: L.divIcon({ className: 'bike-route-direction-chevron', html: '<span></span>', iconSize: [18, 18], iconAnchor: [9, 9] }),
      interactive: false, zIndexOffset: 700,
    }).addTo(routeMap);
    const el = marker.getElement()?.querySelector('span');
    if (el) el.style.transform = `rotate(${bearing}deg)`;
  }

  const bounds = L.latLngBounds(routeCoords);
  if (start?.lat != null && start?.lon != null) bounds.extend([Number(start.lat), Number(start.lon)]);
  if (end?.lat != null && end?.lon != null) bounds.extend([Number(end.lat), Number(end.lon)]);
  if (bounds.isValid()) routeMap.fitBounds(bounds, { padding: [18, 18], maxZoom: 16 });

  const usedLabels = new Map();
  for (const feature of features) {
    const pr = feature?.properties || {};
    const label = pr.label || pr.layer_type;
    if (label) usedLabels.set(label, pr.color || '#666');
  }
  if (isTransit && Array.isArray(vis.transit_lines_used) && vis.transit_lines_used.length > 0) {
    const transitBadges = vis.transit_lines_used.map(l => {
      const color = l.route_color ? (l.route_color.startsWith('#') ? l.route_color : '#' + l.route_color) : '#2563eb';
      const name = l.route_short_name || l.route_long_name || 'Transit';
      const type = l.route_type_name || 'Transit';
      return `<span><i style="background:${escapeHtml(color)}"></i>${escapeHtml(type)} ${escapeHtml(name)}</span>`;
    }).join('');
    wrapper.querySelector('.bike-route-legend').innerHTML =
      '<div class="bike-route-legend-title">Transit Lines Used</div>' + transitBadges;
  } else {
    wrapper.querySelector('.bike-route-legend').innerHTML =
      '<div class="bike-route-legend-title">Final route</div>' +
      [...usedLabels.entries()].map(([label, color]) => `<span><i style="background:${escapeHtml(color)}"></i>${escapeHtml(label)}</span>`).join('');
  }
  setTimeout(() => routeMap.invalidateSize(), 100);
}

/* ── Generic chat artifacts: table / chart / map ─────────────────────────
   Any approved tool can emit zero or more of these (agents/artifacts.py)
   as a side effect of doing its normal work — a deterministic classifier
   decides table vs chart vs map from the actual shape of what the tool
   returned, optionally steered by a presentation hint the agent passed
   along. This is the single place that turns that generic contract into
   pixels; renderBikeCrimeAnalysisInChat/renderBikeFinalRouteInChat above
   predate this and are reused as-is for map_kind 'bike_crime_analysis'
   and 'bike_route'. */

const ARTIFACT_CHART_COLORS = ['#2563eb', '#f97316', '#16a34a', '#7c3aed', '#dc2626', '#0891b2'];

function renderArtifactsInChat(messageEl, artifacts) {
  for (const artifact of (artifacts || [])) {
    if (!artifact || !artifact.type) continue;
    try {
      if (artifact.type === 'map') {
        if (artifact.map_kind === 'bike_crime_analysis') {
          renderBikeCrimeAnalysisInChat(messageEl, artifact.analysis);
        } else if (artifact.map_kind === 'bike_route' || artifact.map_kind === 'transit_route') {
          renderBikeFinalRouteInChat(messageEl, artifact);
        } else if (artifact.map_kind === 'points') {
          renderPointsMapArtifactInChat(messageEl, artifact);
        }
      } else if (artifact.type === 'chart') {
        renderChartArtifactInChat(messageEl, artifact);
      } else if (artifact.type === 'table') {
        renderTableArtifactInChat(messageEl, artifact);
      }
    } catch (e) {
      console.error('Failed to render chat artifact of type', artifact.type, e);
    }
  }
}

function prettifyKey(k) {
  return String(k).replace(/[_-]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function truncateLabel(s, max = 11) {
  return s.length > max ? s.slice(0, max - 1) + '…' : s;
}

function formatAxisNumber(v) {
  const n = Number(v) || 0;
  const abs = Math.abs(n);
  if (abs >= 1e9) return (n / 1e9).toFixed(1).replace(/\.0$/, '') + 'B';
  if (abs >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
  if (abs >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, '') + 'K';
  return Number.isInteger(n) ? String(n) : n.toFixed(1);
}

function niceAxisMax(maxVal) {
  if (!Number.isFinite(maxVal) || maxVal <= 0) return 1;
  const magnitude = Math.pow(10, Math.floor(Math.log10(maxVal)));
  const norm = maxVal / magnitude;
  const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
  return step * magnitude;
}

function renderTableArtifactInChat(messageEl, table) {
  const bubble = messageEl.querySelector('.bubble');
  const columns = table?.columns || [];
  if (!bubble || !columns.length) return;
  const rows = table.rows || [];
  const formatCell = (v) => {
    if (v === null || v === undefined || v === '') return '<span class="chat-table-empty">—</span>';
    if (typeof v === 'number') return escapeHtml(v.toLocaleString(undefined, { maximumFractionDigits: 2 }));
    return escapeHtml(String(v));
  };
  const thead = `<tr>${columns.map(c => `<th>${escapeHtml(c.label || c.key)}</th>`).join('')}</tr>`;
  const tbody = rows.map(row =>
    `<tr>${columns.map(c => `<td>${formatCell(row[c.key])}</td>`).join('')}</tr>`
  ).join('');
  const note = table.truncated
    ? `<div class="chat-artifact-note">Showing ${rows.length.toLocaleString()} of ${(table.total_rows || rows.length).toLocaleString()} rows</div>`
    : '';
  const wrap = document.createElement('div');
  wrap.className = 'chat-artifact chat-table-artifact';
  wrap.innerHTML = `
    ${table.title ? `<div class="chat-artifact-title">${escapeHtml(table.title)}</div>` : ''}
    <div class="chat-table-scroll"><table><thead>${thead}</thead><tbody>${tbody}</tbody></table></div>
    ${note}
  `;
  bubble.appendChild(wrap);
}

function renderChartArtifactInChat(messageEl, chart) {
  const bubble = messageEl.querySelector('.bubble');
  const series = (chart?.series || []).filter(s => Array.isArray(s.values) && s.values.length);
  const categories = chart?.categories || [];
  if (!bubble || !series.length || !categories.length) return;

  const width = 520, height = 280;
  const padL = 52, padR = 16, padT = chart.title ? 30 : 14, padB = 40;
  const plotW = width - padL - padR, plotH = height - padT - padB;
  const n = categories.length;

  const allValues = series.flatMap(s => s.values).filter(v => Number.isFinite(v));
  const maxVal = niceAxisMax(Math.max(0, ...allValues, 0));
  const minVal = Math.min(0, ...allValues, 0);
  const span = (maxVal - minVal) || 1;
  const yFor = (v) => padT + plotH - ((Number(v) || 0) - minVal) / span * plotH;

  const gridLines = [];
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const v = maxVal * i / ticks;
    const y = yFor(v);
    gridLines.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}" stroke="#e5e7eb" stroke-width="1"/>`);
    gridLines.push(`<text x="${padL - 8}" y="${(y + 3).toFixed(1)}" font-size="10" fill="#6b7280" text-anchor="end">${escapeHtml(formatAxisNumber(v))}</text>`);
  }

  let plot = '';
  const maxLabels = 10;
  const labelStep = Math.max(1, Math.ceil(n / maxLabels));

  if (chart.chart_kind === 'line') {
    const xFor = (i) => padL + (n === 1 ? plotW / 2 : i * plotW / (n - 1));
    series.forEach((s, si) => {
      const color = s.color || ARTIFACT_CHART_COLORS[si % ARTIFACT_CHART_COLORS.length];
      const pts = s.values.map((v, i) => Number.isFinite(v) ? `${xFor(i).toFixed(1)},${yFor(v).toFixed(1)}` : null).filter(Boolean);
      if (pts.length > 1) plot += `<polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`;
      s.values.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        plot += `<circle cx="${xFor(i).toFixed(1)}" cy="${yFor(v).toFixed(1)}" r="3" fill="${color}"><title>${escapeHtml(String(categories[i]))}: ${escapeHtml(String(v))}</title></circle>`;
      });
    });
    categories.forEach((c, i) => {
      if (i % labelStep !== 0 && i !== n - 1) return;
      plot += `<text x="${xFor(i).toFixed(1)}" y="${height - padB + 16}" font-size="10" fill="#6b7280" text-anchor="middle">${escapeHtml(truncateLabel(String(c)))}</text>`;
    });
  } else {
    const groupW = plotW / n;
    const barGap = 0.24;
    const barW = (groupW * (1 - barGap)) / series.length;
    series.forEach((s, si) => {
      const color = s.color || ARTIFACT_CHART_COLORS[si % ARTIFACT_CHART_COLORS.length];
      s.values.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        const x = padL + i * groupW + (groupW * barGap) / 2 + si * barW;
        const y0 = yFor(0), y1 = yFor(v);
        const y = Math.min(y0, y1), h = Math.max(1, Math.abs(y1 - y0));
        plot += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1, barW - 2).toFixed(1)}" height="${h.toFixed(1)}" fill="${color}" rx="2"><title>${escapeHtml(String(categories[i]))} \u2014 ${escapeHtml(s.name || '')}: ${escapeHtml(String(v))}</title></rect>`;
      });
    });
    categories.forEach((c, i) => {
      if (i % labelStep !== 0 && i !== n - 1) return;
      const x = padL + i * groupW + groupW / 2;
      plot += `<text x="${x.toFixed(1)}" y="${height - padB + 16}" font-size="10" fill="#6b7280" text-anchor="middle">${escapeHtml(truncateLabel(String(c)))}</text>`;
    });
  }

  const legend = series.length > 1
    ? `<div class="chat-chart-legend">${series.map((s, si) =>
      `<span><i style="background:${s.color || ARTIFACT_CHART_COLORS[si % ARTIFACT_CHART_COLORS.length]}"></i>${escapeHtml(s.name || `Series ${si + 1}`)}</span>`
    ).join('')}</div>`
    : '';

  const wrap = document.createElement('div');
  wrap.className = 'chat-artifact chat-chart-artifact';
  wrap.innerHTML = `
    ${chart.title ? `<div class="chat-artifact-title">${escapeHtml(chart.title)}</div>` : ''}
    <svg viewBox="0 0 ${width} ${height}" class="chat-chart-svg" role="img" aria-label="${escapeHtml(chart.title || 'Chart')}">
      ${gridLines.join('')}
      ${plot}
    </svg>
    ${legend}
  `;
  bubble.appendChild(wrap);
}

function renderPointsMapArtifactInChat(messageEl, mapArtifact) {
  injectBikeChatStyles();
  const bubble = messageEl.querySelector('.bubble');
  const points = (mapArtifact?.points || [])
    .map(p => ({ lat: Number(p.lat), lon: Number(p.lon), label: p.label, fields: p.fields || {} }))
    .filter(p => Number.isFinite(p.lat) && Number.isFinite(p.lon));
  if (!bubble || !points.length) return;

  const note = mapArtifact.truncated
    ? `<div class="chat-artifact-note">Showing ${points.length.toLocaleString()} of ${(mapArtifact.total_points || points.length).toLocaleString()} points</div>`
    : '';
  const wrap = document.createElement('div');
  wrap.className = 'chat-artifact chat-map-artifact';
  wrap.innerHTML = `
    ${mapArtifact.title ? `<div class="chat-artifact-title">${escapeHtml(mapArtifact.title)}</div>` : ''}
    <div class="chat-artifact-map"></div>
    ${note}
  `;
  bubble.appendChild(wrap);

  const mapEl = wrap.querySelector('.chat-artifact-map');
  const pointsMap = makeEmbeddedLeafletMap(mapEl, [points[0].lat, points[0].lon]);
  const bounds = L.latLngBounds([]);
  for (const p of points) {
    const marker = L.marker([p.lat, p.lon]).addTo(pointsMap);
    const fieldLines = Object.entries(p.fields || {})
      .filter(([, v]) => v !== null && v !== undefined && v !== '')
      .slice(0, 6)
      .map(([k, v]) => `<div><strong>${escapeHtml(prettifyKey(k))}:</strong> ${escapeHtml(String(v))}</div>`)
      .join('');
    marker.bindPopup(`${p.label ? `<strong>${escapeHtml(p.label)}</strong>` : ''}${fieldLines}`);
    bounds.extend([p.lat, p.lon]);
  }
  if (bounds.isValid()) pointsMap.fitBounds(bounds, { padding: [24, 24], maxZoom: 15 });
  setTimeout(() => pointsMap.invalidateSize(), 100);
}

/* ── Thinking UI Controller ───────────────────────────────────────────── */
const ThinkingUI = {
  currentTurnId: null,
  eventSource: null,
  pollTimer: null,
  lastState: null,
  isOpen: false,

  init() {
    const toggleBtn = document.getElementById('btn-toggle-thinking');
    const closeBtn = document.getElementById('btn-close-thinking');
    if (toggleBtn) {
      toggleBtn.addEventListener('click', () => {
        if (this.isOpen) this.close();
        else this.open();
      });
    }
    if (closeBtn) {
      closeBtn.addEventListener('click', () => this.close());
    }
  },

  open() {
    const panel = document.getElementById('thinking-panel');
    const toggleBtn = document.getElementById('btn-toggle-thinking');
    if (panel) panel.classList.add('open');
    if (toggleBtn) {
      toggleBtn.classList.add('active');
      toggleBtn.setAttribute('aria-expanded', 'true');
    }
    this.isOpen = true;
  },

  close() {
    const panel = document.getElementById('thinking-panel');
    const toggleBtn = document.getElementById('btn-toggle-thinking');
    if (panel) panel.classList.remove('open');
    if (toggleBtn) {
      toggleBtn.classList.remove('active');
      toggleBtn.setAttribute('aria-expanded', 'false');
    }
    this.isOpen = false;
  },

  renderSteps(stateData) {
    if (!stateData) return;
    this.lastState = stateData;
    const listEl = document.getElementById('thinking-progress-list');
    const introEl = document.getElementById('thinking-intro-text');
    const badgeEl = document.getElementById('thinking-status-badge');
    if (!listEl) return;

    if (introEl) introEl.style.display = 'none';

    const steps = stateData.steps || [];
    listEl.innerHTML = '';

    steps.forEach(s => {
      const div = document.createElement('div');
      const st = s.status || 'pending';
      div.className = `thinking-step step-${st}`;
      div.setAttribute('data-step-id', s.id);
      div.setAttribute('data-status', st);

      let bullet = 'o';
      let title = s.title;
      if (st === 'completed') {
        bullet = '✓';
        title = s.id === 'start' ? 'Started' : s.title;
      } else if (st === 'running') {
        bullet = '●';
        title = s.id === 'start' ? 'Starting' : s.title;
      } else if (st === 'failed') {
        bullet = '✗';
      }

      div.innerHTML = `<span class="step-bullet">${bullet}</span><span class="step-title">${escapeHtml(title)}</span>`;
      listEl.appendChild(div);
    });

    if (badgeEl) {
      badgeEl.className = 'thinking-status-badge';
      if (stateData.is_complete) {
        const hasFailed = steps.some(s => s.status === 'failed');
        if (hasFailed) {
          badgeEl.classList.add('failed');
          badgeEl.textContent = 'Failed';
        } else {
          badgeEl.classList.add('completed');
          badgeEl.textContent = 'Completed';
        }
      } else {
        badgeEl.classList.add('running');
        badgeEl.textContent = 'Thinking...';
      }
    }
  },

  startTurn(turnId) {
    this.currentTurnId = turnId;
    this.cleanupStream();
    this.open();

    // Optimistic first paint only: the server sends the agent's real plan for this turn within a moment,
    // so the step list is never duplicated here.
    const initialState = {
      turn_id: turnId,
      is_complete: false,
      steps: [
        { id: 'start', title: 'Starting', status: 'running' },
        { id: 'result', title: 'result', status: 'pending' },
      ],
    };
    this.renderSteps(initialState);

    try {
      const es = new EventSource(`/api/chat/progress/${encodeURIComponent(turnId)}/stream`);
      this.eventSource = es;

      es.onmessage = (e) => {
        try {
          const data = JSON.parse(e.data);
          this.renderSteps(data);
          if (data.is_complete) {
            this.cleanupStream();
          }
        } catch (err) {
          console.warn('Failed to parse progress SSE:', err);
        }
      };

      es.onerror = () => {
        this.cleanupStream();
        this.startPolling(turnId);
      };
    } catch (err) {
      this.startPolling(turnId);
    }
  },

  startPolling(turnId) {
    if (this.pollTimer) clearInterval(this.pollTimer);
    let misses = 0;
    this.pollTimer = setInterval(async () => {
      try {
        const resp = await fetch(`/api/chat/progress/${encodeURIComponent(turnId)}`);
        if (resp.ok) {
          misses = 0;
          const data = await resp.json();
          this.renderSteps(data);
          if (data.is_complete) {
            this.cleanupStream();
          }
        } else if (resp.status === 404 && ++misses >= 25) {
          this.cleanupStream();   // the turn never registered (the request was rejected)
        }
      } catch (e) {
        // quiet fallback
      }
    }, 400);
  },

  cleanupStream() {
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
    if (this.pollTimer) {
      clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
  },

  finishTurn(turnId, isSuccess = true) {
    this.cleanupStream();
    if (!this.lastState) return;
    const steps = (this.lastState.steps || []).map(s => {
      if (isSuccess) {
        return { ...s, status: 'completed', title: s.id === 'start' ? 'Started' : s.title };
      }
      return s.status === 'running' ? { ...s, status: 'failed' } : s;
    });
    if (!isSuccess && !steps.some(s => s.status === 'failed') && steps.length) {
      steps[steps.length - 1] = { ...steps[steps.length - 1], status: 'failed' };
    }
    this.renderSteps({ ...this.lastState, is_complete: true, steps });
  }
};
window.ThinkingUI = ThinkingUI;

async function sendGeneralMessage() {
  const input = document.getElementById('general-chat-input');
  const msg = input.value.trim();
  if (!msg) return;

  input.value = '';
  const sendBtn = document.getElementById('general-chat-send');
  sendBtn.disabled = true;

  const turnId = 'turn_' + Date.now() + '_' + Math.random().toString(36).slice(2, 8);
  ThinkingUI.startTurn(turnId);

  appendMsg('general', 'user', msg);
  const typing = appendTyping('general');

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: await ownerHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ message: msg, history: state.generalChatHistory, turn_id: turnId, session_id: getSessionId() }),
    });
    const data = await resp.json();
    typing.remove();
    const assistantTraceUrl = data?.observability?.trace_url || null;
    const assistantMsg = appendMsg('general', 'assistant', data.reply, assistantTraceUrl);
    renderArtifactsInChat(assistantMsg, data.artifacts);
    state.generalChatHistory = data.history;
    ThinkingUI.finishTurn(turnId, true);
  } catch (e) {
    typing.remove();
    appendMsg('general', 'assistant', `Error: ${e.message}`);
    ThinkingUI.finishTurn(turnId, false);
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

document.getElementById('general-chat-send').addEventListener('click', sendGeneralMessage);
document.getElementById('general-chat-input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendGeneralMessage(); }
});

/* ── Map layers ─────────────────────────────────────────────────────────────── */
/* The Houses layer (this file, above) plus every other map layer — Crime, Bike Routes, Risk (NRI),
   Population, Sold Homes, Commute, and anything approved on the Data page — are all built and toggled
   by static/layers.js, which reads the catalog-driven layer list from /api/layers. It reaches into
   this file for two things only: `map` and `clusterGroup` (to show/hide the Houses layer), the same
   way commute.js already reaches into `map` and `state`. */

/* ── Bike route planner ───────────────────────────────────────────────── */
let bikeRouteLayer = null;

function clearBikeRoute() {
  if (bikeRouteLayer) {
    map.removeLayer(bikeRouteLayer);
    bikeRouteLayer = null;
  }
  const panel = document.getElementById('bike-route-result');
  if (panel) panel.innerHTML = '';
}

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function BikeRouteControl() {
  const Control = L.Control.extend({
    options: { position: 'topleft' },
    onAdd() {
      const div = L.DomUtil.create('div', 'bike-route-control');
      div.innerHTML = `
        <div class="bike-route-title">🚲 Find a bikeable route</div>
        <input id="bike-route-start" placeholder="Start: Mount Washington" />
        <input id="bike-route-end" placeholder="End: Point State Park" />
        <button id="bike-route-submit" type="button">Find Route</button>
        <div id="bike-route-status" class="route-status"></div>
        <div id="bike-route-result" class="route-status"></div>
        <div class="route-attribution">Uses OpenStreetMap, Nominatim, and local BikePGH network. Endpoints can be place names or addresses.</div>
      `;
      L.DomEvent.disableClickPropagation(div);
      L.DomEvent.disableScrollPropagation(div);
      div.querySelector('#bike-route-submit').addEventListener('click', findBikeRoute);
      return div;
    }
  });
  return Control;
}

async function findBikeRoute() {
  const start = document.getElementById('bike-route-start')?.value.trim();
  const end = document.getElementById('bike-route-end')?.value.trim();
  const status = document.getElementById('bike-route-status');
  const result = document.getElementById('bike-route-result');
  if (!start || !end) {
    status.textContent = 'Enter both a start and destination.';
    return;
  }

  clearBikeRoute();
  status.textContent = 'Finding places and routing…';
  try {
    const resp = await fetch('/api/bike/route', {
      method: 'POST',
      headers: await ownerHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ start, end, city: 'Pittsburgh, PA' })
    });
    const raw = await resp.text();
    let data = null;
    try { data = raw ? JSON.parse(raw) : {}; } catch (_) { }
    if (!resp.ok) throw new Error(data?.detail || raw || `HTTP ${resp.status}`);
    const coords = data.route.shape || [];
    if (coords.length < 2) throw new Error('No route geometry was returned.');

    bikeRouteLayer = L.polyline(coords, {
      color: '#2563eb',
      weight: 7,
      opacity: 0.9
    }).addTo(map);

    const bounds = bikeRouteLayer.getBounds();
    if (bounds.isValid()) map.fitBounds(bounds.pad(0.12));

    const summary = data.route.summary || {};
    const facilities = data.route.local_bike_facilities || {};
    const minutes = summary.time != null ? Math.round(Number(summary.time) / 60) : null;
    result.innerHTML =
      `<b>${escapeHtml(data.start.display_name)}</b> → <b>${escapeHtml(data.end.display_name)}</b><br>` +
      `${summary.length != null ? Number(summary.length).toFixed(1) + ' mi' : ''}` +
      `${minutes != null ? ` · ~${minutes} min` : ''}<br>` +
      `Mapped BikePGH facility overlap: ${Number(facilities.facility_overlap_pct || 0).toFixed(0)}%` +
      `${facilities.facility_segments?.length ? `<br>${facilities.facility_segments.map(x => escapeHtml(x.label)).join(', ')}` : ''}` +
      `<br><small>${escapeHtml(data.note || '')}</small>`;
    status.textContent = `Route found (${data.alternatives_considered || 1} route option(s) considered).`;
  } catch (e) {
    console.error(e);
    status.textContent = `Route error: ${e.message || e}`;
  }
}

/* ── Boot ────────────────────────────────────────────────────────────── */
loadHouses().catch(e => {
  document.getElementById('stats-badge').textContent = 'Map data unavailable';
  console.error(e);
});
ThinkingUI.init();
map.addControl(new (BikeRouteControl())());   // BikeRouteControl() returns the control CLASS; instantiate it (was `new BikeRouteControl()`, which made Leaflet call .addTo on a class and abort the rest of this script)

// Deep link from the Data page: /#general-chat opens the General Chat sidebar tab.
if (location.hash === '#general-chat') {
  window.addEventListener('load', () => { setTimeout(openGeneralChat, 300); });
}
