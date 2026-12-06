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
        return '/api/logs/raw/' + String(relLog || '').split('/').map(encodeURIComponent).join('/');
    }

    function backfillTargetFor(log) {
        return (log && (log.rel_dir || log.rel_log)) || '';
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = {
            escapeHtml, dimsText, sortEntries, filterByResolution, groupEntries, effectiveSameScale,
            sameScaleWidth, previewSrc, lockLabel, compareItemFor, backfillTargetFor, rawLogUrl,
        };
    }
    if (typeof window === 'undefined' || typeof document === 'undefined') return;

    // ------------------------------------------------------------------
    // Panel
    // ------------------------------------------------------------------

    const API = '/api/logs';
    const POLL_MS = 500;
    const STALE_MS = 5000;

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
                logs: [], filter: '', checked: new Set(), listError: '', listLoadedAt: 0,
                backfill: { state: 'idle' }, cacheBuster: '',
                entries: [], resolutions: [], loadedLogs: [], loading: false, galleryError: '',
                sort: 'log', reverse: false, group: 'none', resolution: 'all',
                layout: 'uniform', size: 220, scale: 30,
                captions: { model: true, prompt: false, filename: false, source: false },
                compare: [], notice: '',
            };
            this.pollTimer = null;
            this.noticeTimer = null;
            this.onCompareClosed = () => { this.state.compare = []; this.renderGallery(); };
        }

        connectedCallback() {
            if (this.dataset.ready) return;
            this.dataset.ready = '1';
            this.buildSkeleton();
            this.addEventListener('click', (event) => this.handleClick(event));
            this.addEventListener('change', (event) => this.handleChange(event));
            this.addEventListener('input', (event) => this.handleInput(event));
            window.addEventListener('nex-compare:closed', this.onCompareClosed);
            if (typeof IntersectionObserver === 'function') {
                this.observer = new IntersectionObserver((records) => {
                    if (records.some((r) => r.isIntersecting) && Date.now() - this.state.listLoadedAt > STALE_MS) this.refreshList();
                });
                this.observer.observe(this);
            }
            this.refreshList();
        }

        disconnectedCallback() {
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
                            <button type="button" class="nlp-btn" data-act="refresh" title="Rescan the outputs folder">Refresh</button>
                        </div>
                        <div class="nlp-side-tools">
                            <button type="button" class="nlp-btn" data-act="select-all">All</button>
                            <button type="button" class="nlp-btn" data-act="select-none">None</button>
                            <button type="button" class="nlp-btn" data-act="select-missing" title="Check logs whose images lack a preview">Missing Previews</button>
                            <span class="nlp-muted" data-role="checked-count"></span>
                        </div>
                        <button type="button" class="nlp-btn nlp-primary nlp-wide" data-act="backfill-selected" title="Create 1024px previews for checked logs and their folders">Create Previews (Selected)</button>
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
        }

        // ---- log list -------------------------------------------------

        visibleLogs() {
            const needle = this.state.filter.trim().toLowerCase();
            if (!needle) return this.state.logs;
            return this.state.logs.filter((log) => [log.display_path, log.rel_log, log.label].some((v) => String(v || '').toLowerCase().includes(needle)));
        }

        async refreshList() {
            try {
                const payload = await api('/list');
                this.state.logs = payload.logs || [];
                this.state.listError = '';
                this.state.listLoadedAt = Date.now();
                const known = new Set(this.state.logs.map((l) => l.rel_log));
                this.state.checked = new Set(Array.from(this.state.checked).filter((rel) => known.has(rel)));
                if (payload.backfill) this.applyBackfill(payload.backfill, false);
            } catch (error) {
                this.state.listError = 'Could not list logs: ' + error.message;
            }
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
            const html = logs.map((log) => {
                const lock = lockLabel(log.lock);
                const missing = Number(log.previews_missing) || 0;
                const previewBadge = !log.images_present ? ''
                    : (missing > 0
                        ? `<span class="nlp-badge is-warn" title="${missing} of ${log.images_present} images have no fresh preview">${missing} no preview</span>`
                        : '<span class="nlp-badge is-ok" title="Every image has a fresh preview">previews ok</span>');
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
                            ${lock ? `<span class="nlp-badge is-lock" title="${escapeHtml(log.lock.detail)}">${escapeHtml(lock)}</span>` : ''}
                        </div>
                        <div class="nlp-log-actions">
                            <button type="button" class="nlp-mini" data-act="load-log" data-log="${escapeHtml(log.rel_log)}">Load</button>
                            <button type="button" class="nlp-mini" data-act="backfill-log" data-log="${escapeHtml(log.rel_log)}" title="Create previews for this log's folder">Previews</button>
                            <a class="nlp-mini" href="${escapeHtml(rawLogUrl(log.rel_log))}" target="_blank" rel="noopener">Raw</a>
                        </div>
                    </div>`;
            }).join('');
            this.$('[data-role="list"]').innerHTML = html || `<p class="nlp-muted">${this.state.logs.length ? 'No logs match the filter.' : 'No logs found in the outputs folder.'}</p>`;
            this.updateCheckedCount();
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

        renderResolutionOptions() {
            const select = this.$('[data-role="resolution"]');
            const options = ['<option value="all">All sizes (' + this.state.entries.length + ')</option>'].concat(
                this.state.resolutions.map((r) => `<option value="${escapeHtml(r.key)}">${escapeHtml(r.key === 'unknown' ? 'Unknown' : r.width + '×' + r.height)} (${r.count})</option>`));
            select.innerHTML = options.join('');
            select.value = this.state.resolution;
        }

        visibleEntries() {
            return sortEntries(filterByResolution(this.state.entries, this.state.resolution), this.state.sort, this.state.reverse);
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
            else if (!entries.length) html = '<p class="nlp-muted">No images match the size filter.</p>';
            else {
                html = groupEntries(entries, s.group).map((group) => `
                    ${group.label ? `<h4 class="nlp-group-title">${escapeHtml(group.label)} <span class="nlp-muted">${group.entries.length}</span></h4>` : ''}
                    <div class="nlp-cards">${group.entries.map((entry) => this.cardHtml(entry, { scale })).join('')}</div>`).join('');
            }
            gallery.innerHTML = html;
            const count = this.$('[data-role="loaded-count"]');
            count.textContent = s.entries.length ? entries.length + ' / ' + s.entries.length + ' images · ' + s.loadedLogs.length + ' logs' : '';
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
