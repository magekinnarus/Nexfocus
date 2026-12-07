(function () {
    'use strict';

    // ------------------------------------------------------------------
    // Pure helpers (also exercised headlessly by the verification script)
    // ------------------------------------------------------------------

    const MAX_COMPARE = 4;
    const SAME_SCALE_MIN_CARD = 96;
    const SAME_SCALE_MAX_CARD = 720;
    const UNKNOWN_CARD_WIDTH = 220;

    function escapeHtml(value) {
        return String(value == null ? '' : value)
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    }

    function posInt(value) {
        const n = Number(value);
        return Number.isFinite(n) && n > 0 ? Math.round(n) : 0;
    }

    function dimsText(entry) {
        const w = posInt(entry && entry.width);
        const h = posInt(entry && entry.height);
        return w && h ? w + '×' + h : '';
    }

    function numericOrNull(value) {
        const n = parseFloat(value);
        return Number.isFinite(n) ? n : null;
    }

    /** Stable sort of entries. `sort`: log | model | time | seed | area. `reverse` flips the result. */
    function sortEntries(entries, sort, reverse) {
        const rows = entries.map((entry, index) => ({ entry, index }));
        const nullsLast = (a, b) => (a === null ? (b === null ? 0 : 1) : (b === null ? -1 : (a < b ? -1 : (a > b ? 1 : 0))));
        const keyOf = {
            log: () => 0,
            model: (e) => String(e.model || '').toLowerCase() || null,
            time: (e) => e.timestamp || null,
            seed: (e) => numericOrNull(e.seed),
            area: (e) => (posInt(e.width) && posInt(e.height) ? posInt(e.width) * posInt(e.height) : null),
        }[sort] || (() => 0);
        rows.sort((a, b) => nullsLast(keyOf(a.entry), keyOf(b.entry)) || (a.index - b.index));
        const sorted = rows.map((row) => row.entry);
        return reverse ? sorted.reverse() : sorted;
    }

    function filterByResolution(entries, resolutionKey) {
        if (!resolutionKey || resolutionKey === 'all') return entries.slice();
        return entries.filter((entry) => entry.resolution_key === resolutionKey);
    }

    /** Group entries. `mode`: none | size | model | source. Returns [{key, label, entries}]. */
    function groupEntries(entries, mode) {
        if (mode !== 'size' && mode !== 'model' && mode !== 'source') {
            return [{ key: '', label: '', entries }];
        }
        const order = [];
        const buckets = new Map();
        entries.forEach((entry) => {
            let key;
            let label;
            if (mode === 'size') { key = entry.resolution_key || 'unknown'; label = key === 'unknown' ? 'Unknown size' : key.replace('x', '×'); }
            else if (mode === 'model') { key = entry.model || ''; label = key || '(no model)'; }
            else { key = entry.source_log || ''; label = entry.source_display || key; }
            if (!buckets.has(key)) { buckets.set(key, { key, label, entries: [] }); order.push(key); }
            buckets.get(key).entries.push(entry);
        });
        const groups = order.map((key) => buckets.get(key));
        if (mode === 'size') {
            const area = (g) => { const e = g.entries[0]; return posInt(e.width) * posInt(e.height); };
            groups.sort((a, b) => area(b) - area(a));
        } else if (mode === 'model') {
            groups.sort((a, b) => a.label.toLowerCase().localeCompare(b.label.toLowerCase()));
        }
        return groups;
    }

    /** Uniform scale used by Same Scale: the requested scale, lowered only so the largest image stays usable. */
    function effectiveSameScale(entries, scale, maxCardWidth) {
        const cap = maxCardWidth || SAME_SCALE_MAX_CARD;
        const widest = entries.reduce((max, entry) => Math.max(max, posInt(entry.width)), 0);
        return widest > 0 ? Math.min(scale, cap / widest) : scale;
    }

    /** Card image width in Same Scale: true pixel width times scale, clamped to a usable range. */
    function sameScaleWidth(entry, scale, maxCardWidth) {
        const w = posInt(entry && entry.width);
        if (!w) return UNKNOWN_CARD_WIDTH;
        const cap = maxCardWidth || SAME_SCALE_MAX_CARD;
        return Math.min(cap, Math.max(SAME_SCALE_MIN_CARD, Math.round(w * scale)));
    }

    function previewSrc(entry, cacheBuster) {
        if (!entry || !entry.preview_url) return '';
        return entry.preview_url + (cacheBuster ? '&v=' + encodeURIComponent(cacheBuster) : '');
    }

    function lockLabel(lock) {
        if (!lock || !lock.locked) return '';
        return { running: 'RUNNING', queued: 'QUEUED', designated: 'ACTIVE OUTPUT' }[lock.reason] || 'LOCKED';
    }

    function compareItemFor(entry, cacheBuster) {
        return {
            url: previewSrc(entry, cacheBuster),
            fullUrl: entry.full_url,
            isPreview: !!entry.has_preview,
            filename: entry.filename,
            model: entry.model,
            width: entry.width,
            height: entry.height,
            sourceLog: entry.source_log,
        };
    }

    function rawLogUrl(relLog) {
        const text = String(relLog || '');
        const at = text.indexOf('::');
        const encode = (rel) => rel.split('/').map(encodeURIComponent).join('/');
        if (at > 0) return '/api/logs/raw-root/' + encodeURIComponent(text.slice(0, at)) + '/' + encode(text.slice(at + 2));
        return '/api/logs/raw/' + encode(text);
    }

    /** Logs grouped under their workspace folder, in the folders' order: [{root, logs}]. */
    function groupLogsByRoot(logs, roots) {
        return (roots || []).map((root) => ({ root, logs: (logs || []).filter((log) => (log.root_id || 'main') === root.id) }));
    }

    /** Size buckets of the given entries, shaped and ordered like the server's `resolutions`. */
    function computeResolutions(entries) {
        const buckets = new Map();
        entries.forEach((entry) => {
            const key = entry.resolution_key || 'unknown';
            if (!buckets.has(key)) buckets.set(key, { key, width: key === 'unknown' ? null : entry.width, height: key === 'unknown' ? null : entry.height, count: 0 });
            buckets.get(key).count += 1;
        });
        return Array.from(buckets.values()).sort((a, b) => ((a.key === 'unknown') - (b.key === 'unknown')) || (b.count - a.count) || (a.key < b.key ? -1 : (a.key > b.key ? 1 : 0)));
    }

    function backfillTargetFor(log) {
        return (log && (log.rel_dir || log.rel_log)) || '';
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = {
            escapeHtml, dimsText, sortEntries, filterByResolution, groupEntries, effectiveSameScale,
            sameScaleWidth, previewSrc, lockLabel, compareItemFor, backfillTargetFor, rawLogUrl, groupLogsByRoot, computeResolutions,
        };
    }
    if (typeof window === 'undefined' || typeof document === 'undefined') return;

    // ------------------------------------------------------------------
    // Panel
    // ------------------------------------------------------------------

    const API = '/api/logs';
    const POLL_MS = 500;
    const LIST_MAX_AGE_MS = 30000;  // a list older than this is rescanned when the tab is shown again, never on a timer

    async function api(path, options) {
        const response = await fetch(API + path, options);
        let payload = null;
        try { payload = await response.json(); } catch (error) { payload = null; }
        if (!response.ok) {
            const error = new Error((payload && payload.detail) ? String(payload.detail) : 'HTTP ' + response.status);
            error.status = response.status;
            throw error;
        }
        return payload;
    }

    function postJson(path, body) {
        return api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    }

    class NexLogPanel extends HTMLElement {
        constructor() {
            super();
            this.state = {
                logs: [], roots: [], collapsedRoots: new Set(), filter: '', checked: new Set(), listError: '', listLoadedAt: 0,
                hideMissing: false, cleanPlan: null,
                addFolder: { open: false, path: '', label: '', error: '', busy: false, picking: false, browse: null },
                backfill: { state: 'idle' }, cacheBuster: '', listLoading: false, fullscreen: false, sidebarHidden: false,
                entries: [], resolutions: [], loadedLogs: [], loading: false, galleryError: '',
                sort: 'log', reverse: false, group: 'none', resolution: 'all',
                layout: 'uniform', size: 220, scale: 30,
                captions: { model: true, prompt: false, filename: false, source: false },
                compare: [], notice: '',
            };
            this.pollTimer = null;
            this.noticeTimer = null;
            this._portaling = false;  // true while the element is moved between its tab slot and the full-screen host
            this._anchor = null;
            this._fsHost = null;
            this.onCompareClosed = () => { this.state.compare = []; this.renderGallery(); };
            this.onKeydown = (event) => this.handleKeydown(event);
        }

        connectedCallback() {
            if (this._portaling) return;
            if (this.dataset.ready) return;
            this.dataset.ready = '1';
            this.buildSkeleton();
            this.addEventListener('click', (event) => this.handleClick(event));
            this.addEventListener('change', (event) => this.handleChange(event));
            this.addEventListener('input', (event) => this.handleInput(event));
            window.addEventListener('nex-compare:closed', this.onCompareClosed);
            document.addEventListener('keydown', this.onKeydown);
            // The list is scanned when the tab is shown and the list is missing or older than LIST_MAX_AGE_MS, so an
            // Output Folder change shows up on the next visit. Never on a timer: a rescan walks the whole outputs tree,
            // which a cloud drive cannot afford. Refresh and a finished backfill also rescan.
            if (typeof IntersectionObserver === 'function') {
                this.observer = new IntersectionObserver((records) => {
                    if (records.some((r) => r.isIntersecting)) this.ensureListLoaded();
                });
                this.observer.observe(this);
            } else {
                this.ensureListLoaded();
            }
        }

        disconnectedCallback() {
            if (this._portaling) return;
            document.body.classList.remove('nlp-fullscreen-open');
            document.removeEventListener('keydown', this.onKeydown);
            window.removeEventListener('nex-compare:closed', this.onCompareClosed);
            window.clearInterval(this.pollTimer);
            window.clearTimeout(this.noticeTimer);
            if (this.observer) this.observer.disconnect();
        }

        $(selector) { return this.querySelector(selector); }

        // ---- skeleton -------------------------------------------------

        buildSkeleton() {
            this.innerHTML = `
                <div class="nlp-shell">
                    <aside class="nlp-side">
                        <div class="nlp-side-head">
                            <input type="text" data-role="filter" placeholder="Filter logs or folders..." autocomplete="off">
                            <button type="button" class="nlp-btn" data-act="refresh" title="Rescan the workspace folders">Refresh</button>
                            <button type="button" class="nlp-btn" data-act="add-folder" title="Add another folder of logs to this workspace">+ Add Folder</button>
                        </div>
                        <div class="nlp-addfolder" data-role="add-folder" hidden></div>
                        <div class="nlp-side-tools">
                            <button type="button" class="nlp-btn" data-act="select-all">All</button>
                            <button type="button" class="nlp-btn" data-act="select-none">None</button>
                            <button type="button" class="nlp-btn" data-act="select-missing" title="Check logs whose images lack a preview">Missing Previews</button>
                            <span class="nlp-muted" data-role="checked-count"></span>
                        </div>
                        <button type="button" class="nlp-btn nlp-primary nlp-wide" data-act="backfill-selected" title="Create 1024px previews for checked logs and their folders">Create Previews (Selected)</button>
                        <button type="button" class="nlp-btn nlp-wide" data-act="clean-selected" title="Remove log entries whose image file is gone, from the checked logs (a backup is kept)">Clean Missing (Selected)</button>
                        <div class="nlp-clean" data-role="clean" hidden></div>
                        <div class="nlp-backfill" data-role="backfill" hidden></div>
                        <p class="nlp-error" data-role="list-error" hidden></p>
                        <div class="nlp-list" data-role="list"></div>
                    </aside>
                    <section class="nlp-main">
                        <div class="nlp-toolbar">
                            <button type="button" class="nlp-btn nlp-primary" data-act="load-checked">Load Checked Logs</button>
                            <label>Sort <select data-role="sort">
                                <option value="log">Log order</option><option value="model">Model (A–Z)</option>
                                <option value="time">Time</option><option value="seed">Seed</option><option value="area">Resolution (area)</option>
                            </select></label>
                            <label class="nlp-check"><input type="checkbox" data-role="reverse"> Reverse</label>
                            <label>Group <select data-role="group">
                                <option value="none">None</option><option value="size">By Size (W×H)</option>
                                <option value="model">By Model</option><option value="source">By Source Log</option>
                            </select></label>
                            <label>Size <select data-role="resolution"><option value="all">All sizes</option></select></label>
                            <label class="nlp-check" title="Hide entries whose image file is gone (display only; the log is not changed)"><input type="checkbox" data-role="hide-missing"> Hide missing</label>
                            <span class="nlp-spacer"></span>
                            <button type="button" class="nlp-btn" data-act="toggle-sidebar" title="Hide or show the log list">Hide Logs</button>
                            <button type="button" class="nlp-btn" data-act="toggle-fullscreen" title="Fill the browser window (Esc to exit)">Full Screen</button>
                        </div>
                        <div class="nlp-toolbar">
                            <label>Layout <select data-role="layout">
                                <option value="uniform">Uniform</option><option value="natural">Natural</option><option value="same-scale">Same Scale</option>
                            </select></label>
                            <label><span data-role="size-label">Card</span> <input type="range" data-role="size"></label>
                            <span class="nlp-captions">
                                <label class="nlp-check"><input type="checkbox" data-caption="model" checked> Model</label>
                                <label class="nlp-check"><input type="checkbox" data-caption="prompt"> Prompt</label>
                                <label class="nlp-check"><input type="checkbox" data-caption="filename"> Filename</label>
                                <label class="nlp-check"><input type="checkbox" data-caption="source"> Source</label>
                            </span>
                            <span class="nlp-spacer"></span>
                            <button type="button" class="nlp-btn nlp-primary" data-act="open-compare" data-role="compare-btn" disabled>Compare (0/4)</button>
                            <button type="button" class="nlp-btn" data-act="clear-compare">Clear Compare</button>
                            <span class="nlp-badge" data-role="loaded-count"></span>
                        </div>
                        <p class="nlp-notice" data-role="notice"></p>
                        <div class="nlp-gallery-scroll"><div data-role="gallery"></div></div>
                    </section>
                </div>`;
            this.syncSizeControl();
            this.renderList();
            this.renderGallery();
            this.renderAddFolder();
            this.renderClean();
        }

        syncSizeControl() {
            const input = this.$('[data-role="size"]');
            const label = this.$('[data-role="size-label"]');
            if (this.state.layout === 'same-scale') {
                input.min = '15'; input.max = '60'; input.step = '1'; input.value = String(this.state.scale);
                label.textContent = 'Scale ' + this.state.scale + '%';
            } else {
                input.min = '140'; input.max = '420'; input.step = '10'; input.value = String(this.state.size);
                label.textContent = 'Card ' + this.state.size + 'px';
            }
        }

        notify(text) {
            this.state.notice = text;
            const node = this.$('[data-role="notice"]');
            node.textContent = text;
            node.classList.toggle('is-visible', Boolean(text));
            window.clearTimeout(this.noticeTimer);
            if (text) this.noticeTimer = window.setTimeout(() => this.notify(''), 3200);
        }

        // ---- events ---------------------------------------------------

        handleInput(event) {
            const target = event.target;
            if (target.matches('[data-role="filter"]')) {
                this.state.filter = target.value;
                this.renderList();
            } else if (target.matches('[data-role="af-path"]')) {
                this.state.addFolder.path = target.value;
            } else if (target.matches('[data-role="af-label"]')) {
                this.state.addFolder.label = target.value;
            } else if (target.matches('[data-role="size"]')) {
                const value = Number(target.value);
                if (this.state.layout === 'same-scale') this.state.scale = value; else this.state.size = value;
                this.syncSizeControl();
                this.applyGalleryStyle();
                if (this.state.layout === 'same-scale') this.renderGallery();
            }
        }

        handleChange(event) {
            const target = event.target;
            const role = target.dataset && target.dataset.role;
            if (target.dataset && target.dataset.logCheck !== undefined) {
                if (target.checked) this.state.checked.add(target.dataset.logCheck); else this.state.checked.delete(target.dataset.logCheck);
                this.updateCheckedCount();
                return;
            }
            if (target.dataset && target.dataset.caption) {
                this.state.captions[target.dataset.caption] = target.checked;
                this.renderGallery();
                return;
            }
            if (role === 'clean-orphans') { if (this.state.cleanPlan) this.state.cleanPlan.orphans = target.checked; return; }
            if (role === 'hide-missing') {
                this.state.hideMissing = target.checked;
                this.renderResolutionOptions();
                const keys = this.resolutionBuckets().map((r) => r.key);
                if (this.state.resolution !== 'all' && !keys.includes(this.state.resolution)) this.state.resolution = 'all';
                this.renderResolutionOptions();
                this.renderGallery();
                return;
            }
            if (role === 'sort') this.state.sort = target.value;
            else if (role === 'reverse') this.state.reverse = target.checked;
            else if (role === 'group') this.state.group = target.value;
            else if (role === 'resolution') this.state.resolution = target.value;
            else if (role === 'layout') { this.state.layout = target.value; this.syncSizeControl(); }
            else return;
            this.renderGallery();
        }

        handleClick(event) {
            const actNode = event.target.closest('[data-act]');
            if (actNode) {
                this.runAction(actNode.dataset.act, actNode, event);
                return;
            }
            const card = event.target.closest('.nlp-card');
            if (card && !event.target.closest('a, button')) this.toggleCompare(card.dataset.key);
        }

        runAction(act, node, event) {
            const logRel = node.dataset.log || '';
            if (act === 'refresh') this.refreshList();
            else if (act === 'select-all') { this.visibleLogs().forEach((l) => this.state.checked.add(l.rel_log)); this.renderList(); }
            else if (act === 'select-none') { this.visibleLogs().forEach((l) => this.state.checked.delete(l.rel_log)); this.renderList(); }
            else if (act === 'select-missing') {
                this.state.checked = new Set(this.state.logs.filter((l) => l.previews_missing > 0).map((l) => l.rel_log));
                this.renderList();
            } else if (act === 'backfill-selected') {
                const targets = this.state.logs.filter((l) => this.state.checked.has(l.rel_log)).map(backfillTargetFor);
                this.startBackfill(Array.from(new Set(targets)));
            } else if (act === 'backfill-log') {
                const log = this.state.logs.find((l) => l.rel_log === logRel);
                if (log) this.startBackfill([backfillTargetFor(log)]);
            } else if (act === 'load-log') this.loadLogs([logRel]);
            else if (act === 'load-checked') this.loadLogs(this.state.logs.filter((l) => this.state.checked.has(l.rel_log)).map((l) => l.rel_log));
            else if (act === 'cancel-backfill') this.cancelBackfill();
            else if (act === 'compare') { event.stopPropagation(); this.toggleCompare(node.closest('.nlp-card').dataset.key); }
            else if (act === 'stage') { event.stopPropagation(); this.stageEntry(node); }
            else if (act === 'open-compare') this.openCompare();
            else if (act === 'clear-compare') { this.state.compare = []; this.renderGallery(); }
            else if (act === 'toggle-sidebar') this.setSidebarHidden(!this.state.sidebarHidden);
            else if (act === 'toggle-fullscreen') this.setFullscreen(!this.state.fullscreen);
            else if (act === 'toggle-root') this.toggleRoot(node.dataset.root);
            else if (act === 'remove-root') this.removeRoot(node.dataset.root);
            else if (act === 'add-folder') this.openAddFolder();
            else if (act === 'af-cancel') { this.state.addFolder = { open: false, path: '', label: '', error: '', busy: false, browse: null }; this.renderAddFolder(); }
            else if (act === 'af-add') this.addFolder();
            else if (act === 'af-browse') this.pickFolder();
            else if (act === 'af-go') this.browseFolders(node.dataset.path || '');
            else if (act === 'af-use') { this.state.addFolder.path = node.dataset.path || ''; this.renderAddFolder(); }
            else if (act === 'clean-log') this.startClean([logRel]);
            else if (act === 'clean-selected') {
                const rels = this.state.logs.filter((l) => this.state.checked.has(l.rel_log) && Number(l.images_missing) > 0).map((l) => l.rel_log);
                if (rels.length) this.startClean(rels); else this.notify('None of the checked logs have missing images.');
            } else if (act === 'clean-confirm') this.confirmClean();
            else if (act === 'clean-cancel' || act === 'clean-close') { this.state.cleanPlan = null; this.renderClean(); }
        }

        // ---- layout: collapsible log list and full-screen portal -----------

        setSidebarHidden(hidden) {
            this.state.sidebarHidden = !!hidden;
            const shell = this.$('.nlp-shell');
            if (shell) shell.classList.toggle('is-sidebar-hidden', this.state.sidebarHidden);
            const button = this.$('[data-act="toggle-sidebar"]');
            if (button) button.textContent = this.state.sidebarHidden ? 'Show Logs' : 'Hide Logs';
        }

        setFullscreen(on) {
            on = !!on;
            if (on === this.state.fullscreen) return;
            this._portaling = true;  // moving the element fires disconnected/connected callbacks; neither may reset state
            try {
                if (on) {
                    const host = document.getElementById('nex-log-fullscreen-host') || document.createElement('div');
                    host.id = 'nex-log-fullscreen-host';
                    host.className = 'nlp-fullscreen-host';
                    const anchor = document.createElement('div');
                    anchor.className = 'nlp-anchor';
                    anchor.hidden = true;
                    if (this.parentNode) this.parentNode.insertBefore(anchor, this);
                    document.body.appendChild(host);
                    host.appendChild(this);
                    this._anchor = anchor;
                    this._fsHost = host;
                } else {
                    const anchor = this._anchor;
                    const slot = anchor && anchor.parentNode ? anchor.parentNode : document.getElementById('nex-log-viewer-panel');
                    if (slot) {
                        if (anchor && anchor.parentNode) slot.insertBefore(this, anchor);
                        else slot.appendChild(this);
                    }
                    if (anchor && anchor.parentNode) anchor.parentNode.removeChild(anchor);
                    if (this._fsHost && this._fsHost.parentNode) this._fsHost.parentNode.removeChild(this._fsHost);
                    this._anchor = null;
                    this._fsHost = null;
                }
            } finally {
                this._portaling = false;
            }
            this.state.fullscreen = on;
            this.classList.toggle('is-fullscreen', on);
            document.body.classList.toggle('nlp-fullscreen-open', on);
            const button = this.$('[data-act="toggle-fullscreen"]');
            if (button) button.textContent = on ? 'Exit Full Screen' : 'Full Screen';
        }

        handleKeydown(event) {
            if (event.key !== 'Escape' || !this.state.fullscreen || event.defaultPrevented) return;
            const compare = document.querySelector('#nex-compare-overlay');
            if (compare && !compare.classList.contains('is-hidden')) return;  // the Compare Viewer closes first
            const active = document.activeElement;
            if (active && (['INPUT', 'TEXTAREA', 'SELECT'].includes(active.tagName) || active.isContentEditable)) return;
            this.setFullscreen(false);
        }

        // ---- log list -------------------------------------------------

        visibleLogs() {
            const needle = this.state.filter.trim().toLowerCase();
            if (!needle) return this.state.logs;
            return this.state.logs.filter((log) => [log.display_path, log.rel_log, log.label, log.root_label].some((v) => String(v || '').toLowerCase().includes(needle)));
        }

        ensureListLoaded() {
            if (this.state.listLoading) return;
            if (!this.state.listLoadedAt || Date.now() - this.state.listLoadedAt > LIST_MAX_AGE_MS) this.refreshList();
        }

        async refreshList() {
            this.state.listLoading = true;
            try {
                const payload = await api('/list');
                this.state.logs = payload.logs || [];
                this.state.roots = payload.roots || [];
                this.state.listError = '';
                this.state.listLoadedAt = Date.now();
                const known = new Set(this.state.logs.map((l) => l.rel_log));
                this.state.checked = new Set(Array.from(this.state.checked).filter((rel) => known.has(rel)));
                if (payload.backfill) this.applyBackfill(payload.backfill, false);
            } catch (error) {
                this.state.listError = 'Could not list logs: ' + error.message;
            }
            this.state.listLoading = false;
            this.renderList();
        }

        updateCheckedCount() {
            this.$('[data-role="checked-count"]').textContent = this.state.checked.size ? this.state.checked.size + ' checked' : '';
        }

        renderList() {
            const errorNode = this.$('[data-role="list-error"]');
            errorNode.hidden = !this.state.listError;
            errorNode.textContent = this.state.listError;
            const logs = this.visibleLogs();
            const roots = this.state.roots || [];
            const rowHtml = (log) => {
                const lock = lockLabel(log.lock);
                const missing = Number(log.previews_missing) || 0;
                const gone = Number(log.images_missing) || 0;
                const previewBadge = !log.images_present ? ''
                    : (missing > 0
                        ? `<span class="nlp-badge is-warn" title="${missing} of ${log.images_present} images have no fresh preview">${missing} no preview</span>`
                        : '<span class="nlp-badge is-ok" title="Every image has a fresh preview">previews ok</span>');
                const goneBadge = gone > 0
                    ? `<span class="nlp-badge is-warn" title="${gone} of this log's ${Number(log.entries_count) || 0} entries point to image files that are missing from disk (deleted or moved)">${gone} missing</span>` : '';
                return `
                    <div class="nlp-log">
                        <label class="nlp-log-name" title="${escapeHtml(log.rel_log)}">
                            <input type="checkbox" data-log-check="${escapeHtml(log.rel_log)}"${this.state.checked.has(log.rel_log) ? ' checked' : ''}>
                            <span>${escapeHtml(log.display_path || log.rel_log)}</span>
                        </label>
                        <div class="nlp-log-badges">
                            <span class="nlp-badge">${Number(log.entries_count) || 0} img</span>
                            <span class="nlp-badge">${Number(log.models_count) || 0}m</span>
                            ${previewBadge}
                            ${goneBadge}
                            ${lock ? `<span class="nlp-badge is-lock" title="${escapeHtml(log.lock.detail)}">${escapeHtml(lock)}</span>` : ''}
                        </div>
                        <div class="nlp-log-actions">
                            <button type="button" class="nlp-mini" data-act="load-log" data-log="${escapeHtml(log.rel_log)}">Load</button>
                            <button type="button" class="nlp-mini" data-act="backfill-log" data-log="${escapeHtml(log.rel_log)}" title="Create previews for this log's folder">Previews</button>
                            ${gone > 0 ? `<button type="button" class="nlp-mini" data-act="clean-log" data-log="${escapeHtml(log.rel_log)}" title="Remove the ${gone} entries whose image is missing (a backup is kept)">Clean</button>` : ''}
                            <a class="nlp-mini" href="${escapeHtml(rawLogUrl(log.rel_log))}" target="_blank" rel="noopener">Raw</a>
                        </div>
                    </div>`;
            };
            let html;
            if (roots.length <= 1) {
                html = logs.map(rowHtml).join('');
            } else {
                html = groupLogsByRoot(logs, roots).map(({ root, logs: rows }) => {
                    const collapsed = this.state.collapsedRoots.has(root.id);
                    const total = Number(root.count) || 0;
                    const count = rows.length === total ? String(total) : rows.length + ' / ' + total;
                    const head = `<div class="nlp-root${root.exists === false || root.conflict ? ' is-offline' : ''}">
                        <button type="button" class="nlp-root-head" data-act="toggle-root" data-root="${escapeHtml(root.id)}" title="${escapeHtml(root.path)}"><span class="nlp-caret">${collapsed ? '▸' : '▾'}</span> ${escapeHtml(root.label)} <span class="nlp-muted">(${count})</span></button>
                        ${root.removable ? `<button type="button" class="nlp-root-x" data-act="remove-root" data-root="${escapeHtml(root.id)}" title="Remove from the workspace (the files stay on disk)">×</button>` : ''}
                    </div>`;
                    let body = '';
                    if (!collapsed) {
                        if (root.exists === false || root.conflict) body = `<p class="nlp-error nlp-root-note">${escapeHtml(root.error || 'Folder not found')}</p>`;
                        else body = rows.map(rowHtml).join('') || `<p class="nlp-muted nlp-root-note">${this.state.filter.trim() ? 'No logs match the filter.' : 'No logs found.'}</p>`;
                    }
                    return `<div class="nlp-rootgroup">${head}${body}</div>`;
                }).join('');
            }
            this.$('[data-role="list"]').innerHTML = html || `<p class="nlp-muted">${this.state.logs.length ? 'No logs match the filter.' : 'No logs found in the outputs folder.'}</p>`;
            this.updateCheckedCount();
        }

        toggleRoot(id) {
            if (!id) return;
            if (this.state.collapsedRoots.has(id)) this.state.collapsedRoots.delete(id); else this.state.collapsedRoots.add(id);
            this.renderList();
        }

        // ---- workspace folders (add / browse / remove) ------------------

        openAddFolder() {
            const open = !this.state.addFolder.open;
            this.state.addFolder = Object.assign(this.state.addFolder, { open, error: '', busy: false, browse: open ? this.state.addFolder.browse : null });
            this.renderAddFolder();
        }

        renderAddFolder() {
            const node = this.$('[data-role="add-folder"]');
            const a = this.state.addFolder;
            node.hidden = !a.open;
            if (!a.open) { node.innerHTML = ''; return; }
            let browse = '';
            if (a.browse) {
                const b = a.browse;
                const up = b.parent ? `<button type="button" class="nlp-mini" data-act="af-go" data-path="${escapeHtml(b.parent)}">↑ Up</button>` : (b.path ? '<button type="button" class="nlp-mini" data-act="af-go" data-path="">↑ Places</button>' : '');
                const use = b.path ? `<button type="button" class="nlp-mini" data-act="af-use" data-path="${escapeHtml(b.path)}">Use this folder</button>` : '';
                browse = `<div class="nlp-browse">
                    <div class="nlp-browse-head">${up}${use}<span class="nlp-muted nlp-ellipsis" title="${escapeHtml(b.path || '')}">${escapeHtml(b.path || 'Places')}</span></div>
                    <div class="nlp-browse-list">${(b.dirs || []).map((d) => `<button type="button" class="nlp-browse-dir" data-act="af-go" data-path="${escapeHtml(d.path)}" title="${escapeHtml(d.path)}">📁 ${escapeHtml(d.name)}</button>`).join('') || '<p class="nlp-muted">No sub-folders.</p>'}</div>
                </div>`;
            }
            node.innerHTML = `
                <input type="text" data-role="af-path" placeholder="Full path of a folder of logs, e.g. D:\\Archive" value="${escapeHtml(a.path)}" autocomplete="off">
                <input type="text" data-role="af-label" placeholder="Label (optional)" value="${escapeHtml(a.label)}" autocomplete="off">
                <div class="nlp-af-actions">
                    <button type="button" class="nlp-btn nlp-primary" data-act="af-add"${a.busy ? ' disabled' : ''}>Add</button>
                    <button type="button" class="nlp-btn" data-act="af-browse"${a.picking ? ' disabled' : ''}>${a.picking ? 'Waiting for the dialog…' : 'Browse...'}</button>
                    <button type="button" class="nlp-btn" data-act="af-cancel">Cancel</button>
                </div>
                ${a.error ? `<p class="nlp-error">${escapeHtml(a.error)}</p>` : ''}
                ${browse}`;
        }

        /** The computer's own folder dialog when this server can show one; otherwise the in-page folder list. */
        async pickFolder() {
            const a = this.state.addFolder;
            const typed = a.path.trim();
            if (a.picking) return;
            a.picking = true; a.error = '';
            this.renderAddFolder();
            let fallback = false;
            try {
                const out = await postJson('/pick-folder', { initial: typed });
                if (!out.available) fallback = true;
                else if (out.path) { a.path = out.path; a.browse = null; }
            } catch (error) {
                fallback = true;  // not the local computer, or no dialog: the list below still works
            }
            a.picking = false;
            if (fallback) { await this.browseFolders(typed); return; }
            this.renderAddFolder();
        }

        async browseFolders(path) {
            const a = this.state.addFolder;
            try {
                a.browse = await api('/browse' + (path ? '?path=' + encodeURIComponent(path) : ''));
                a.error = '';
            } catch (error) {
                a.error = 'Could not browse "' + path + '": ' + error.message;
                if (path) {  // a mistyped path must not strand the user: fall back to the quick-start places
                    try { a.browse = await api('/browse'); } catch (ignored) { /* the error above stands */ }
                }
            }
            this.renderAddFolder();
        }

        async addFolder() {
            const a = this.state.addFolder;
            const path = a.path.trim();
            if (!path) { a.error = 'Enter or browse to a folder first.'; this.renderAddFolder(); return; }
            a.busy = true; a.error = ''; this.renderAddFolder();
            try {
                await postJson('/roots', { path, label: a.label.trim() });
                this.state.addFolder = { open: false, path: '', label: '', error: '', busy: false, browse: null };
                this.renderAddFolder();
                this.notify('Folder added to the workspace.');
                await this.refreshList();
            } catch (error) {
                a.busy = false; a.error = error.message;
                this.renderAddFolder();
            }
        }

        async removeRoot(id) {
            if (!id || id === 'main') return;
            try {
                await api('/roots/' + encodeURIComponent(id), { method: 'DELETE' });
            } catch (error) {
                this.notify('Could not remove the folder: ' + error.message);
                return;
            }
            const mine = (rel) => String(rel || '').startsWith(id + '::');
            this.state.checked = new Set(Array.from(this.state.checked).filter((rel) => !mine(rel)));
            this.state.collapsedRoots.delete(id);
            if (this.state.loadedLogs.some(mine)) {
                this.state.loadedLogs = this.state.loadedLogs.filter((rel) => !mine(rel));
                this.state.entries = this.state.entries.filter((e) => !mine(e.source_log));
                this.state.compare = this.state.compare.filter((key) => this.state.entries.some((e) => e._key === key));
                this.renderResolutionOptions();
                this.renderGallery();
            }
            this.notify('Removed from the workspace. The files on disk are untouched.');
            await this.refreshList();
        }

        // ---- clean missing ----------------------------------------------

        logName(rel) {
            const log = this.state.logs.find((l) => l.rel_log === rel);
            if (!log) return rel;
            return ((this.state.roots || []).length > 1 && log.root_label ? log.root_label + ' / ' : '') + (log.display_path || rel);
        }

        async startClean(rels) {
            try {
                const out = await postJson('/clean-missing', { logs: rels, dry_run: true });
                this.state.cleanPlan = { results: out.results || [], totals: out.totals || {}, orphans: false, busy: false, error: '' };
            } catch (error) {
                this.state.cleanPlan = null;
                this.notify('Could not check the logs: ' + error.message);
            }
            this.renderClean();
        }

        renderClean() {
            const node = this.$('[data-role="clean"]');
            const plan = this.state.cleanPlan;
            node.hidden = !plan;
            if (!plan) { node.innerHTML = ''; return; }
            if (plan.done) {
                const rows = (plan.done.results || []).filter((r) => r.rewritten || r.orphan_previews_removed);
                const t = plan.done.totals || {};
                node.innerHTML = `
                    <strong>Cleaned ${rows.length} log${rows.length === 1 ? '' : 's'}</strong>
                    <p class="nlp-muted">Removed ${Number(t.removed) || 0} entries, kept ${Number(t.kept) || 0}${t.orphan_previews_removed ? '; deleted ' + t.orphan_previews_removed + ' orphan previews' : ''}.</p>
                    <ul class="nlp-clean-list">${rows.map((r) => `<li>${escapeHtml(this.logName(r.rel_log))}: ${r.removed} removed${r.backup ? ' · backup <code>' + escapeHtml(r.backup) + '</code>' : ''}</li>`).join('')}</ul>
                    <div class="nlp-af-actions"><button type="button" class="nlp-btn" data-act="clean-close">Close</button></div>`;
                return;
            }
            const results = plan.results || [];
            const orphanCount = results.filter((r) => !r.locked).reduce((n, r) => n + (Number(r.orphan_previews) || 0), 0);
            const doable = results.filter((r) => !r.locked && (r.removed > 0 || (plan.orphans && r.orphan_previews > 0)));
            const lines = results.map((r) => {
                const name = escapeHtml(this.logName(r.rel_log));
                if (r.locked) return `<li><span class="nlp-warn">${name}: in use, skipped</span> <span class="nlp-muted">${escapeHtml((r.lock && r.lock.detail) || '')}</span></li>`;
                if (!r.removed) return `<li>${name}: <span class="nlp-muted">nothing to remove</span></li>`;
                const extra = [];
                if (r.kept === 0) extra.push('<span class="nlp-warn">leaves an empty log</span>');
                if (r.cross_folder_missing > 0) extra.push(`<span class="nlp-muted">${r.cross_folder_missing} point outside this folder (merged log)</span>`);
                return `<li>${name}: ${r.removed} missing to remove, ${r.kept} kept ${extra.join(' · ')}</li>`;
            }).join('');
            node.innerHTML = `
                <strong>Clean missing entries</strong>
                <ul class="nlp-clean-list">${lines}</ul>
                <p class="nlp-muted">The original of each cleaned log is saved beside it as <code>log.html.bak</code> first. Image files are never touched.</p>
                ${orphanCount > 0 ? `<label class="nlp-check"><input type="checkbox" data-role="clean-orphans"${plan.orphans ? ' checked' : ''}> Also remove ${orphanCount} orphan preview file${orphanCount === 1 ? '' : 's'}</label>` : ''}
                ${plan.error ? `<p class="nlp-error">${escapeHtml(plan.error)}</p>` : ''}
                <div class="nlp-af-actions">
                    <button type="button" class="nlp-btn nlp-primary" data-act="clean-confirm"${doable.length && !plan.busy ? '' : ' disabled'}>Clean ${doable.length} log${doable.length === 1 ? '' : 's'}</button>
                    <button type="button" class="nlp-btn" data-act="clean-cancel">Cancel</button>
                </div>`;
        }

        async confirmClean() {
            const plan = this.state.cleanPlan;
            if (!plan || plan.done || plan.busy) return;
            const targets = (plan.results || []).filter((r) => !r.locked && (r.removed > 0 || (plan.orphans && r.orphan_previews > 0))).map((r) => r.rel_log);
            if (!targets.length) return;
            plan.busy = true; plan.error = '';
            this.renderClean();
            try {
                const out = await postJson('/clean-missing', { logs: targets, dry_run: false, clean_orphan_previews: !!plan.orphans, create_backup: true });
                this.state.cleanPlan = { done: out };
                this.renderClean();
                await this.refreshList();
                const cleaned = new Set((out.results || []).filter((r) => r.rewritten).map((r) => r.rel_log));
                if (this.state.loadedLogs.some((rel) => cleaned.has(rel))) await this.loadLogs(this.state.loadedLogs, true);
            } catch (error) {
                plan.busy = false; plan.error = error.message;
                this.renderClean();
            }
        }

        // ---- backfill -------------------------------------------------

        async startBackfill(targets) {
            if (!targets.length) { this.notify('Check at least one log first.'); return; }
            try {
                const snapshot = await postJson('/backfill', { targets, force: false });
                if (snapshot.already_running) this.notify('A preview run is already in progress.');
                this.applyBackfill(snapshot, false);
                this.pollBackfill();
            } catch (error) {
                this.notify('Could not start previews: ' + error.message);
            }
        }

        async cancelBackfill() {
            try {
                const result = await postJson('/backfill/cancel', {});
                this.applyBackfill(result.status, false);
            } catch (error) {
                this.notify('Could not cancel: ' + error.message);
            }
        }

        pollBackfill() {
            window.clearInterval(this.pollTimer);
            this.pollTimer = window.setInterval(async () => {
                try {
                    this.applyBackfill(await api('/backfill/status'), true);
                } catch (error) {
                    window.clearInterval(this.pollTimer);
                }
            }, POLL_MS);
        }

        applyBackfill(status, polled) {
            const previous = this.state.backfill && this.state.backfill.state;
            this.state.backfill = status || { state: 'idle' };
            const current = this.state.backfill.state;
            this.renderBackfill();
            if (current === 'running') {
                if (!this.pollTimer || !polled) this.pollBackfill();
                return;
            }
            window.clearInterval(this.pollTimer);
            this.pollTimer = null;
            if (previous === 'running' && (current === 'completed' || current === 'cancelled' || current === 'error')) {
                this.state.cacheBuster = String(Date.now());
                this.refreshList();
                if (this.state.loadedLogs.length) this.loadLogs(this.state.loadedLogs, true);
            }
        }

        renderBackfill() {
            const node = this.$('[data-role="backfill"]');
            const s = this.state.backfill || {};
            const state = s.state || 'idle';
            if (state === 'idle') { node.hidden = true; node.innerHTML = ''; return; }
            node.hidden = false;
            const total = Number(s.total) || 0;
            const done = Number(s.done) || 0;
            const pct = total ? Math.min(100, Math.round((done / total) * 100)) : (state === 'completed' ? 100 : 0);
            const where = [s.current_folder, s.current_file].filter(Boolean).join('/');
            const errors = Array.isArray(s.errors) && s.errors.length
                ? `<div class="nlp-error" title="${escapeHtml(s.errors.join('\n'))}">${escapeHtml(s.errors[0])}${s.errors.length > 1 ? ' (+' + (s.errors.length - 1) + ' more)' : ''}</div>` : '';
            node.innerHTML = `
                <div class="nlp-progress"><div class="nlp-progress-bar" style="width:${pct}%"></div></div>
                <div class="nlp-backfill-line">
                    <strong>${escapeHtml(state)}</strong> ${done} / ${total}
                    <span class="nlp-muted">created ${Number(s.created) || 0} · skipped ${Number(s.skipped) || 0} · failed ${Number(s.failed) || 0}</span>
                    ${state === 'running' ? `<button type="button" class="nlp-mini" data-act="cancel-backfill"${s.cancel_requested ? ' disabled' : ''}>${s.cancel_requested ? 'Cancelling' : 'Cancel'}</button>` : ''}
                </div>
                ${where && state === 'running' ? `<div class="nlp-muted nlp-ellipsis" title="${escapeHtml(where)}">${escapeHtml(where)}</div>` : ''}
                ${errors}`;
        }

        // ---- gallery --------------------------------------------------

        async loadLogs(rels, keepCompare) {
            if (!rels.length) { this.notify('Check at least one log first.'); return; }
            this.state.loading = true;
            this.state.galleryError = '';
            this.renderGallery();
            try {
                const payload = await postJson('/entries', { logs: rels, preserve_order: true, probe_headers: true });
                this.state.entries = (payload.entries || []).map((entry, index) => Object.assign(entry, { _key: String(index) }));
                this.state.resolutions = payload.resolutions || [];
                this.state.loadedLogs = (payload.logs || []).map((l) => l.rel_log);
                if (!keepCompare) this.state.compare = [];
                else this.state.compare = this.state.compare.filter((key) => this.state.entries.some((e) => e._key === key));
                if (!this.state.resolutions.some((r) => r.key === this.state.resolution)) this.state.resolution = 'all';
            } catch (error) {
                this.state.galleryError = 'Could not load logs: ' + error.message;
            }
            this.state.loading = false;
            this.renderResolutionOptions();
            this.renderGallery();
        }

        poolEntries() {
            return this.state.hideMissing ? this.state.entries.filter((entry) => entry.image_exists !== false && entry.preview_url) : this.state.entries;
        }

        resolutionBuckets() {
            return this.state.hideMissing ? computeResolutions(this.poolEntries()) : this.state.resolutions;
        }

        renderResolutionOptions() {
            const select = this.$('[data-role="resolution"]');
            const options = ['<option value="all">All sizes (' + this.poolEntries().length + ')</option>'].concat(
                this.resolutionBuckets().map((r) => `<option value="${escapeHtml(r.key)}">${escapeHtml(r.key === 'unknown' ? 'Unknown' : r.width + '×' + r.height)} (${r.count})</option>`));
            select.innerHTML = options.join('');
            select.value = this.state.resolution;
        }

        visibleEntries() {
            return sortEntries(filterByResolution(this.poolEntries(), this.state.resolution), this.state.sort, this.state.reverse);
        }

        applyGalleryStyle() {
            const gallery = this.$('[data-role="gallery"]');
            if (gallery) gallery.style.setProperty('--nlp-card-size', this.state.size + 'px');
        }

        cardHtml(entry, ctx) {
            const s = this.state;
            const dims = dimsText(entry);
            const compareIndex = s.compare.indexOf(entry._key);
            const src = previewSrc(entry, s.cacheBuster);
            let mediaStyle = '';
            let cardStyle = '';
            if (s.layout === 'natural' && posInt(entry.width) && posInt(entry.height)) mediaStyle = `aspect-ratio:${posInt(entry.width)} / ${posInt(entry.height)}`;
            if (s.layout === 'same-scale') {
                const width = sameScaleWidth(entry, ctx.scale, SAME_SCALE_MAX_CARD);
                cardStyle = `width:${width}px`;
                mediaStyle = posInt(entry.width) && posInt(entry.height) ? `aspect-ratio:${posInt(entry.width)} / ${posInt(entry.height)}` : 'aspect-ratio:1 / 1';
            }
            const caps = [];
            if (s.captions.model && entry.model) caps.push(`<div class="nlp-cap nlp-cap-model">${escapeHtml(entry.model)}</div>`);
            if (s.captions.prompt && entry.prompt) caps.push(`<div class="nlp-cap nlp-cap-prompt" title="${escapeHtml(entry.prompt)}">${escapeHtml(entry.prompt)}</div>`);
            if (s.captions.filename) caps.push(`<div class="nlp-cap">${escapeHtml(entry.filename)}</div>`);
            if (s.captions.source) caps.push(`<div class="nlp-cap nlp-muted">${escapeHtml(entry.source_display || entry.source_log)}</div>`);
            const media = src
                ? `<img loading="lazy" src="${escapeHtml(src)}" alt="${escapeHtml(entry.filename)}" draggable="false">`
                : '<div class="nlp-missing">Image missing</div>';
            const actions = src
                ? `<button type="button" class="nlp-mini" data-act="compare">${compareIndex >= 0 ? 'Uncompare' : 'Compare'}</button>
                   <a class="nlp-mini" href="${escapeHtml(entry.full_url)}" target="_blank" rel="noopener">Open Full</a>
                   <button type="button" class="nlp-mini" data-act="stage" data-path="${escapeHtml(entry.image_rel)}">Stage</button>`
                : '';
            return `
                <div class="nlp-card${compareIndex >= 0 ? ' is-compared' : ''}" data-key="${escapeHtml(entry._key)}" style="${cardStyle}">
                    <div class="nlp-media" style="${mediaStyle}">
                        ${media}
                        ${dims ? `<span class="nlp-dims">${escapeHtml(dims)}</span>` : ''}
                        ${src ? `<span class="nlp-ptag${entry.has_preview ? ' is-preview' : ''}">${entry.has_preview ? 'PREVIEW' : 'FULL'}</span>` : ''}
                        ${compareIndex >= 0 ? `<span class="nlp-cbadge">C${compareIndex + 1}</span>` : ''}
                    </div>
                    ${caps.length ? `<div class="nlp-caps">${caps.join('')}</div>` : ''}
                    <div class="nlp-actions">${actions}</div>
                </div>`;
        }

        renderGallery() {
            const s = this.state;
            const gallery = this.$('[data-role="gallery"]');
            const entries = this.visibleEntries();
            gallery.className = 'nlp-gallery is-' + s.layout;
            this.applyGalleryStyle();
            const scale = s.layout === 'same-scale' ? effectiveSameScale(entries, s.scale / 100, SAME_SCALE_MAX_CARD) : 0;
            let html = '';
            if (s.loading) html = '<p class="nlp-muted">Loading logs…</p>';
            else if (s.galleryError) html = `<p class="nlp-error">${escapeHtml(s.galleryError)}</p>`;
            else if (!s.entries.length) html = '<p class="nlp-muted">Check one or more logs, then press Load Checked Logs.</p>';
            else if (!entries.length) html = `<p class="nlp-muted">${s.hideMissing && !this.poolEntries().length ? 'Every image in these logs is missing.' : 'No images match the size filter.'}</p>`;
            else {
                html = groupEntries(entries, s.group).map((group) => `
                    ${group.label ? `<h4 class="nlp-group-title">${escapeHtml(group.label)} <span class="nlp-muted">${group.entries.length}</span></h4>` : ''}
                    <div class="nlp-cards">${group.entries.map((entry) => this.cardHtml(entry, { scale })).join('')}</div>`).join('');
            }
            gallery.innerHTML = html;
            const count = this.$('[data-role="loaded-count"]');
            const pool = this.poolEntries().length;
            const hidden = s.entries.length - pool;
            count.textContent = s.entries.length ? entries.length + ' / ' + pool + ' images · ' + s.loadedLogs.length + ' logs' + (hidden > 0 ? ' · ' + hidden + ' missing hidden' : '') : '';
            const button = this.$('[data-role="compare-btn"]');
            button.textContent = 'Compare (' + s.compare.length + '/' + MAX_COMPARE + ')';
            button.disabled = s.compare.length === 0;
        }

        // ---- compare / stage -----------------------------------------

        toggleCompare(key) {
            const s = this.state;
            const entry = s.entries.find((e) => e._key === key);
            if (!entry || !entry.preview_url) return;
            const at = s.compare.indexOf(key);
            if (at >= 0) s.compare.splice(at, 1);
            else if (s.compare.length >= MAX_COMPARE) { this.notify('Compare holds up to 4 images'); return; }
            else s.compare.push(key);
            this.renderGallery();
        }

        openCompare() {
            const items = this.state.compare
                .map((key) => this.state.entries.find((e) => e._key === key))
                .filter(Boolean)
                .map((entry) => compareItemFor(entry, this.state.cacheBuster));
            if (!items.length) return;
            window.dispatchEvent(new CustomEvent('nex-compare:open', { detail: { items } }));
        }

        async stageEntry(button) {
            const path = button.dataset.path;
            if (!path) return;
            const label = button.textContent;
            button.disabled = true;
            try {
                await postJson('/stage', { path });
                button.textContent = 'Staged!';
                const refresh = document.querySelector('#staging-panel-refresh');
                if (refresh) refresh.click();
            } catch (error) {
                button.textContent = 'Failed';
                this.notify('Could not stage: ' + error.message);
            }
            window.setTimeout(() => { button.textContent = label; button.disabled = false; }, 1500);
        }
    }

    if (!customElements.get('nex-log-panel')) {
        customElements.define('nex-log-panel', NexLogPanel);
    }
})();
