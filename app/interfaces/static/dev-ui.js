(() => {
  const $ = (id) => document.getElementById(id);
  const dom = {
    adjuntoForm: $("adjuntoForm"),
    disDetNroInput: $("disDetNroInput"),
    btnConsultarAdjunto: $("btnConsultarAdjunto"),
    adjuntoStatus: $("adjuntoStatus"),
    adjuntoResultsPanel: $("adjuntoResultsPanel"),
    grupoSelector: $("grupoSelector"),
    btnProcessDispensa: $("btnProcessDispensa"),
    adjuntoSourceBadge: $("adjuntoSourceBadge"),
    adjuntoDownloadLink: $("adjuntoDownloadLink"),
    adjuntoSelector: $("adjuntoSelector"),
    adjuntoViewer: $("adjuntoViewer"),
    soapSourceBadge: $("soapSourceBadge"),
    soapDownloadLink: $("soapDownloadLink"),
    soapSelector: $("soapSelector"),
    soapViewer: $("soapViewer"),
    erpTablePanel: $("erpTablePanel"),
    erpTableSummary: $("erpTableSummary"),
    erpResponseTableBody: $("erpResponseTableBody"),
    btnToggleErpJson: $("btnToggleErpJson"),
    erpJsonPreview: $("erpJsonPreview"),
    pdfInput: $("pdfInput"),
    pdfUploadLabel: $("pdfUploadLabel"),
    resultsPanel: $("resultsPanel"),
    resultStatusBadge: $("resultStatusBadge"),
    resultFilename: $("resultFilename"),
    resultImages: $("resultImages"),
    btnCamera: $("btnCamara"),
    btnCaptureCamera: $("btnCaptureCamera"),
    toggleNotifs: $("toggleNotifs"),
    statusText: $("statusText"),
    video: $("video"),
    videoContainer: $("videoContainer"),
    overlay: $("overlay"),
    captureCanvas: $("captureCanvas"),
    toastContainer: $("toastContainer"),
  };

  const ERP_SIGNATURE_USER = "Z-IA";
  const EMPTY_ATTACHMENT_MSG = "No existe un documento adjunto asociado al registro.";
  const NO_INVOICES_MSG = "No existen facturas asociadas al registro.";

  const apiBase =
    window.location.protocol === "file:"
      ? "http://localhost:8000"
      : window.location.origin;
  const erpApiBase = window.ERP_API_BASE || apiBase;
  const wsUrl = `${apiBase.startsWith("https") ? "wss" : "ws"}://${new URL(apiBase).host}/ws/detect`;

  // --- API & artifact loading ------------------------------------------------

  function formatDetail(detail, fallback) {
    if (typeof detail === "string" && detail.trim()) return detail;
    if (Array.isArray(detail)) {
      const parts = detail
        .map((item) => (typeof item === "string" ? item : item?.msg))
        .filter((text) => typeof text === "string" && text.trim());
      if (parts.length) return parts.join("; ");
    }
    return fallback;
  }

  // Only http(s) links from the ERP are rendered; javascript:/data: would run in this origin.
  function safeHttpUrl(value) {
    if (typeof value !== "string") return "";
    try {
      const url = new URL(value.trim());
      return url.protocol === "https:" || url.protocol === "http:" ? url.href : "";
    } catch {
      return "";
    }
  }

  function apiFetch(url, options = {}) {
    const target = new URL(url, apiBase);
    const allowed = [new URL(apiBase).origin, new URL(erpApiBase).origin];
    if (!allowed.includes(target.origin)) {
      throw new Error("Origen de API no permitido.");
    }
    const headers = new Headers(options.headers);
    return fetch(target.href, { ...options, headers, redirect: "error" });
  }

  const artifactUrls = new Set();
  let artifactGeneration = 0;
  function releaseArtifacts() {
    artifactGeneration += 1;
    artifactUrls.forEach((url) => URL.revokeObjectURL(url));
    artifactUrls.clear();
  }

  async function loadArtifact(url, img, generation) {
    try {
      const res = await apiFetch(`${apiBase}${url}`);
      if (!res.ok) {
        if (res.status === 401 || res.status === 403) {
          throw new Error("No autorizado. Revisa la clave de acceso.");
        }
        if (res.status === 404) {
          throw new Error("Artefacto no disponible o expirado.");
        }
        throw new Error("No se pudo cargar el artefacto.");
      }
      const blob = await res.blob();
      if (generation !== artifactGeneration) return;
      const objectUrl = URL.createObjectURL(blob);
      artifactUrls.add(objectUrl);
      img.src = objectUrl;
    } catch (error) {
      console.error("artifact_load_failed", error);
      if (generation === artifactGeneration) {
        img.replaceWith(
          el("p", {
            className: "doc-viewer-empty",
            text: error.message || "No se pudo cargar el artefacto.",
          }),
        );
      }
    }
  }

  const LIVE_STATUS_META = {
    SIGNATURE_FOUND: ["Firma validada", "success"],
    DOCUMENT_FOUND: ["Acta estable sin firma", "info"],
    UNSTABLE: ["Validando estabilidad", "info"],
    LOW_QUALITY_FRAME: ["Frame con baja calidad", "warning"],
    NO_DOCUMENT: ["Sin documento válido", "muted"],
  };

  const CAMERA_ERRORS = {
    NotFoundError: "No se encontró una cámara conectada o disponible.",
    DevicesNotFoundError: "No se encontró una cámara conectada o disponible.",
    NotAllowedError: "Permiso de cámara denegado por el navegador.",
    PermissionDeniedError: "Permiso de cámara denegado por el navegador.",
    NotReadableError: "La cámara está ocupada por otra aplicación.",
    TrackStartError: "La cámara está ocupada por otra aplicación.",
    OverconstrainedError: "La cámara no soporta la resolución solicitada.",
    ConstraintNotSatisfiedError:
      "La cámara no soporta la resolución solicitada.",
    SecurityError: "El acceso a cámara requiere HTTPS o localhost.",
  };

  const sceneCanvas = document.createElement("canvas");
  sceneCanvas.width = 24;
  sceneCanvas.height = 18;
  const sceneCtx = sceneCanvas.getContext("2d", { willReadFrequently: true });
  const overlayCtx = dom.overlay.getContext("2d");
  const captureCtx = dom.captureCanvas.getContext("2d");

  const state = {
    erp: null,
    activeGroupIndex: 0,
    activeFacturaIndex: 0,
    dispensaAdjunto: null,
    dispensaPdfBlob: null,
    dispensaLabel: "Adjunto",
    adjuntoObjectUrl: null,
    // { url, origin: { disDetNro, disId, disDetId } | null }: a signature is bound to the
    // dispensation group that was active when its upload started.
    signature: null,
    queryGeneration: 0,
    uploadGeneration: 0,
    uploadsInFlight: 0,
    toastCooldown: null,
    stream: null,
    socket: null,
    sendTimer: null,
    slowTimer: null,
    sceneTimer: null,
    frameInFlight: false,
    lastResponseAt: 0,
    pendingSceneSig: null,
    renderedSceneSig: null,
    sceneHits: 0,
    sceneChangedInFlight: false,
    overlayHasDetections: false,
    isDetecting: false,
  };

  const hasText = (v) => typeof v === "string" && v.trim().length > 0;

  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    Object.entries(props).forEach(([k, v]) => {
      if (k === "className") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on"))
        node.addEventListener(k.slice(2).toLowerCase(), v);
      else if (v !== undefined && v !== null) node.setAttribute(k, v);
    });
    children.flat().forEach((c) => c != null && node.append(c));
    return node;
  }

  function setStatus(target, message, tone = "muted") {
    target.textContent = message;
    target.dataset.tone = tone;
  }

  function setBadge(badgeEl, label, variant = "") {
    badgeEl.textContent = label;
    badgeEl.className = variant ? `source-badge ${variant}` : "source-badge";
    badgeEl.hidden = false;
  }

  function showToast(message, type = "info", durationMs = 4000) {
    const key = `${type}:${message}`;
    if (state.toastCooldown === key) return;
    state.toastCooldown = key;
    setTimeout(() => {
      if (state.toastCooldown === key) state.toastCooldown = null;
    }, durationMs + 1500);

    const toast = el("div", {
      className: `toast ${type}`,
      role: "status",
      text: message,
    });
    dom.toastContainer.appendChild(toast);
    setTimeout(() => toast.remove(), durationMs);
  }

  function setUploadLoading(loading, cameraTriggered = false) {
    const label = state.dispensaLabel || "Adjunto";
    dom.btnProcessDispensa.disabled = loading;
    dom.btnCaptureCamera.disabled = loading;
    dom.pdfInput.disabled = loading;
    dom.pdfUploadLabel.textContent = loading
      ? "Procesando PDF..."
      : "Subir PDF local";
    // label comes from the ERP: always text nodes, never markup.
    dom.btnProcessDispensa.replaceChildren(
      ...(loading
        ? [el("span", { className: "spinner" }), `Procesando ${label}...`]
        : [`Procesar ${label} en Pipeline`]),
    );
    dom.btnCaptureCamera.replaceChildren(
      ...(loading && cameraTriggered
        ? [el("span", { className: "spinner" }), "Procesando captura..."]
        : ["Capturar y procesar"]),
    );
  }

  function beginUploadLock(cameraTriggered = false) {
    state.uploadsInFlight += 1;
    setUploadLoading(true, cameraTriggered);
  }

  function endUploadLock() {
    state.uploadsInFlight = Math.max(0, state.uploadsInFlight - 1);
    if (state.uploadsInFlight === 0) setUploadLoading(false);
  }

  function setErpLoading(loading) {
    dom.btnConsultarAdjunto.disabled = loading;
    dom.btnConsultarAdjunto.replaceChildren(
      ...(loading
        ? [el("span", { className: "spinner" }), "Consultando..."]
        : ["Consultar ERP"]),
    );
  }

  function activeOrigin() {
    const group = state.erp?.data?.[state.activeGroupIndex];
    if (!group || !state.erp?.DisDetNro) return null;
    return {
      disDetNro: String(state.erp.DisDetNro),
      disId: String(group.DisId ?? ""),
      disDetId: String(group.DisDetId ?? ""),
    };
  }

  function signatureMatches(group) {
    const origin = state.signature?.origin;
    return Boolean(
      state.signature?.url &&
        origin &&
        state.erp &&
        origin.disDetNro === String(state.erp.DisDetNro) &&
        origin.disId === String(group?.DisId ?? "") &&
        origin.disDetId === String(group?.DisDetId ?? ""),
    );
  }

  function revokeAdjuntoUrl() {
    if (!state.adjuntoObjectUrl) return;
    URL.revokeObjectURL(state.adjuntoObjectUrl);
    state.adjuntoObjectUrl = null;
  }

  function detectMime(bytes, fallback = "application/octet-stream") {
    const b = bytes;
    if (
      b.length >= 5 &&
      b[0] === 0x25 &&
      b[1] === 0x50 &&
      b[2] === 0x44 &&
      b[3] === 0x46 &&
      b[4] === 0x2d
    ) {
      return "application/pdf";
    }
    if (
      b.length >= 4 &&
      b[0] === 0x89 &&
      b[1] === 0x50 &&
      b[2] === 0x4e &&
      b[3] === 0x47
    )
      return "image/png";
    if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff)
      return "image/jpeg";
    return fallback;
  }

  function decodeBase64Document(raw) {
    const match = raw.trim().match(/^data:([^;]+);base64,(.*)$/is);
    const declaredMime = match ? match[1].trim().toLowerCase() : "";
    const normalized = (match ? match[2] : raw.trim())
      .replace(/\s+/g, "")
      .replace(/-/g, "+")
      .replace(/_/g, "/");
    const padded = normalized.padEnd(Math.ceil(normalized.length / 4) * 4, "=");

    let bin;
    try {
      bin = atob(padded);
    } catch {
      throw new Error("El contenido Base64 de AdjDisDoc no es válido.");
    }

    const bytes = Uint8Array.from(bin, (ch) => ch.charCodeAt(0));
    const mimeType = detectMime(
      bytes,
      declaredMime || "application/octet-stream",
    );
    return { blob: new Blob([bytes], { type: mimeType }), mimeType };
  }

  function clearViewer(viewerEl, linkEl, message = "", revoke = false) {
    if (revoke) revokeAdjuntoUrl();
    linkEl.hidden = true;
    linkEl.removeAttribute("href");
    linkEl.removeAttribute("download");
    viewerEl.replaceChildren(
      ...(message
        ? [el("div", { className: "doc-viewer-empty", text: message })]
        : []),
    );
  }

  function clearErpTable(message = "") {
    dom.erpTableSummary.hidden = true;
    dom.erpJsonPreview.hidden = true;
    dom.erpJsonPreview.textContent = "";
    dom.btnToggleErpJson.textContent = "Ver JSON";
    dom.erpResponseTableBody.replaceChildren();
    if (!message) return;
    dom.erpResponseTableBody.appendChild(
      el(
        "tr",
        { className: "erp-table-empty-row" },
        el("td", { colspan: 10, text: message }),
      ),
    );
  }

  function renderChipList(container, items, activeIndex, getLabel, onSelect) {
    container.replaceChildren();
    container.hidden = items.length <= 1;
    if (container.hidden) return;
    items.forEach((item, idx) => {
      container.appendChild(
        el("button", {
          type: "button",
          className: `selector-chip ${idx === activeIndex ? "active" : ""}`,
          text: getLabel(item, idx),
          onClick: () => onSelect(idx),
        }),
      );
    });
  }

  function resolveAttachmentSource(record) {
    if (hasText(record?.AdjDisDoc))
      return { type: "base64", value: record.AdjDisDoc.trim() };
    if (hasText(record?.AdjDisDocUrl))
      return { type: "drive", value: record.AdjDisDocUrl.trim() };
    return { type: "none", value: null };
  }

  function extractDriveFileId(raw) {
    const t = raw.trim();
    return (t.match(/\/d\/([A-Za-z0-9_-]{10,})/) ||
      t.match(/[?&]id=([A-Za-z0-9_-]{10,})/) || [, t])[1];
  }

  function updateProcessButton(record, supported = true) {
    const hasSrc = record && resolveAttachmentSource(record).type !== "none";
    if (!hasSrc || !supported) {
      state.dispensaAdjunto = null;
      state.dispensaLabel = "Adjunto";
      dom.btnProcessDispensa.hidden = true;
      return;
    }
    state.dispensaAdjunto = record;
    state.dispensaLabel =
      String(record.AdjDisNom || "Adjunto").trim() || "Adjunto";
    dom.btnProcessDispensa.textContent = `Procesar ${state.dispensaLabel} en Pipeline`;
    dom.btnProcessDispensa.hidden = false;
  }

  // --- ERP attachments & viewers ---------------------------------------------

  function renderDriveAdjunto(record, rawUrl) {
    const fileId = extractDriveFileId(rawUrl);
    const enc = encodeURIComponent(fileId);
    setBadge(dom.adjuntoSourceBadge, "Google Drive", "drive");
    clearViewer(dom.adjuntoViewer, dom.adjuntoDownloadLink, "", true);
    dom.adjuntoDownloadLink.textContent = "Abrir Drive";
    dom.adjuntoDownloadLink.href = `https://drive.google.com/file/d/${enc}/view`;
    dom.adjuntoDownloadLink.hidden = false;
    dom.adjuntoViewer.appendChild(
      el("iframe", {
        className: "doc-viewer-frame",
        src: `https://drive.google.com/file/d/${enc}/preview`,
        allow: "autoplay",
        title: `Vista previa Google Drive ${fileId}`,
      }),
    );
    updateProcessButton(record, true);
    return "drive";
  }

  function renderBase64Adjunto(record, group, adjuntoIndex, rawValue) {
    setBadge(dom.adjuntoSourceBadge, "Base64", "base64");
    try {
      const { blob, mimeType } = decodeBase64Document(rawValue);
      const isPdf = mimeType === "application/pdf";
      if (isPdf) state.dispensaPdfBlob = blob;
      const ext = isPdf
        ? "pdf"
        : mimeType.startsWith("image/")
          ? mimeType.split("/")[1]
          : "bin";
      const filename = `${state.erp?.DisDetNro || "adjunto"}_${group.DisDetId ?? adjuntoIndex + 1}.${ext}`;
      const objectUrl = URL.createObjectURL(blob);

      clearViewer(dom.adjuntoViewer, dom.adjuntoDownloadLink, "", true);
      state.adjuntoObjectUrl = objectUrl;
      dom.adjuntoDownloadLink.textContent = "Abrir / Descargar";
      dom.adjuntoDownloadLink.href = objectUrl;
      dom.adjuntoDownloadLink.download = filename;
      dom.adjuntoDownloadLink.hidden = false;

      if (isPdf) {
        dom.adjuntoViewer.appendChild(
          el("iframe", {
            className: "doc-viewer-frame",
            src: objectUrl,
            title: filename,
          }),
        );
      } else if (mimeType.startsWith("image/")) {
        dom.adjuntoViewer.appendChild(
          el("img", {
            className: "doc-viewer-image",
            src: objectUrl,
            alt: filename,
          }),
        );
      } else {
        dom.adjuntoViewer.appendChild(
          el("div", {
            className: "doc-viewer-empty",
            text: `Documento (${mimeType}). Usa "Abrir / Descargar".`,
          }),
        );
      }
      updateProcessButton(record, isPdf);
      return "base64";
    } catch (error) {
      clearViewer(
        dom.adjuntoViewer,
        dom.adjuntoDownloadLink,
        error.message,
        true,
      );
      updateProcessButton(record, false);
      return "error";
    }
  }

  function displayPrimaryAdjunto(group, adjuntoIndex) {
    const adjuntos = Array.isArray(group?.adjuntos) ? group.adjuntos : [];
    state.dispensaPdfBlob = null;
    renderChipList(
      dom.adjuntoSelector,
      adjuntos,
      adjuntoIndex,
      (it, i) => it.AdjDisNom || `Adjunto ${i + 1}`,
      (i) => displayPrimaryAdjunto(group, i),
    );

    const record = adjuntos[adjuntoIndex];
    const source = record ? resolveAttachmentSource(record) : { type: "none" };
    if (source.type === "none") {
      setBadge(dom.adjuntoSourceBadge, "Sin adjunto", "empty");
      clearViewer(
        dom.adjuntoViewer,
        dom.adjuntoDownloadLink,
        EMPTY_ATTACHMENT_MSG,
        true,
      );
      updateProcessButton(null, false);
      return "none";
    }
    if (source.type === "drive") return renderDriveAdjunto(record, source.value);
    return renderBase64Adjunto(record, group, adjuntoIndex, source.value);
  }

  function truncateMiddle(value, head = 11, tail = 8) {
    return value.length <= head + tail + 3
      ? value
      : `${value.slice(0, head)}...${value.slice(-tail)}`;
  }

  function makeCopyIdCell(raw, label) {
    const val = hasText(raw) ? raw.trim() : "";
    if (!val) return el("td", { className: "muted-cell", text: "—" });
    return el(
      "td",
      {},
      el(
        "div",
        { className: "id-cell-wrap" },
        el("span", {
          className: "mono-cell id-truncated",
          title: val,
          text: truncateMiddle(val),
        }),
        el("button", {
          type: "button",
          className: "copy-mini-btn",
          title: `Copiar ${label}: ${val}`,
          text: "Copiar",
          onClick: async (e) => {
            e.stopPropagation();
            try {
              await navigator.clipboard.writeText(val);
              showToast(`${label} copiado al portapapeles.`, "success", 2200);
            } catch {
              showToast(`No se pudo copiar ${label}.`, "warning", 2200);
            }
          },
        }),
      ),
    );
  }

  async function segmentedImageToJpegBase64(imageUrl) {
    const res = await apiFetch(`${apiBase}${imageUrl}`);
    if (!res.ok) throw new Error("No se pudo descargar la firma segmentada.");
    const objectUrl = URL.createObjectURL(await res.blob());
    try {
      const img = await new Promise((resolve, reject) => {
        const node = new Image();
        node.onload = () => resolve(node);
        node.onerror = () =>
          reject(new Error("No se pudo cargar la firma segmentada."));
        node.src = objectUrl;
      });
      const canvas = el("canvas");
      canvas.width = img.naturalWidth || img.width;
      canvas.height = img.naturalHeight || img.height;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
      return canvas.toDataURL("image/jpeg", 0.92).split(",")[1] || "";
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  }

  async function updateFacturaSignature(group, factura, btn) {
    if (!state.signature?.url) {
      showToast(
        "Primero procesa el adjunto en el pipeline para extraer la firma.",
        "warning",
      );
      return;
    }
    if (!signatureMatches(group)) {
      showToast(
        "La firma extraída pertenece a otra dispensación. Procésala de nuevo para este detalle.",
        "warning",
      );
      return;
    }
    const signature = state.signature;
    btn.disabled = true;
    btn.textContent = "Actualizando...";
    try {
      const firmaBase64 = await segmentedImageToJpegBase64(signature.url);
      // The signature may have been replaced or the query changed while it downloaded.
      if (state.signature !== signature || !signatureMatches(group)) {
        throw new Error("La firma cambió durante la operación; no se envió al ERP.");
      }
      const res = await apiFetch(`${erpApiBase}/api/v1/erp/dispensaciones/firma`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          DisId: group.DisId,
          DisDetId: group.DisDetId,
          DisDetFacFacSec: factura.DisDetFacFacSec,
          DisDetFirLong: firmaBase64,
          DisDetFirUsuCre: ERP_SIGNATURE_USER,
        }),
      });
      const payload = await res.json().catch(() => ({}));
      if (!res.ok)
        throw new Error(
          formatDetail(payload?.detail, `Error (${res.status}) actualizando la firma.`),
        );

      factura.Firma = "S";
      factura.DisDetFirUsuCre = ERP_SIGNATURE_USER;
      factura.DisDetFirFecCre = new Date().toISOString().slice(0, 19);
      renderErpResponseTable();
      showToast(
        `Firma actualizada en ERP (${factura.FacNro || factura.DisDetFacFacSec}).`,
        "success",
      );
    } catch (error) {
      console.error(error);
      showToast(`Error actualizando firma: ${error.message}`, "warning");
      btn.disabled = false;
      btn.textContent = "Actualizar firma";
    }
  }

  // --- ERP table & SOAP viewer -----------------------------------------------

  function buildNoInvoiceCells(group) {
    return [
      el("td", { className: "muted-cell", text: "—" }),
      // FacturasError means the lookup was skipped: do not present it as "no invoices".
      hasText(group?.FacturasError)
        ? el("td", {
            className: "erp-table-error",
            text: group.FacturasError.trim(),
          })
        : el("td", { className: "muted-cell", text: "Sin factura" }),
      ...Array.from({ length: 5 }, () =>
        el("td", { className: "muted-cell", text: "—" }),
      ),
    ];
  }

  function buildDocUrlCell(f) {
    const docUrl = safeHttpUrl(f.DocumentoUrl);
    if (!docUrl) {
      return el("td", {
        className: f.DocumentoError ? "erp-table-error" : "muted-cell",
        text: f.DocumentoError?.trim() || "—",
      });
    }
    return el(
      "td",
      {},
      el("a", {
        className: "button-link erp-table-link",
        href: docUrl,
        target: "_blank",
        rel: "noopener noreferrer",
        title: docUrl,
        text: "Abrir PDF",
        onClick: (e) => e.stopPropagation(),
      }),
    );
  }

  function buildSignatureActionCell(group, f, disId) {
    const canUpdate = Boolean(disId && hasText(f.DisDetFacFacSec));
    if (!canUpdate) return el("td", { className: "muted-cell", text: "—" });
    const matches = signatureMatches(group);
    const actionBtn = el("button", {
      type: "button",
      className: "button primary erp-action-btn",
      text: "Actualizar firma",
      title: matches
        ? "Enviar firma segmentada al ERP (PUT /api/v1/erp/dispensaciones/firma)"
        : state.signature?.url
          ? "La firma extraída pertenece a otra dispensación"
          : "Procesa primero el documento en el pipeline para habilitar la firma",
      onClick: (e) => {
        e.stopPropagation();
        updateFacturaSignature(group, f, e.currentTarget);
      },
    });
    actionBtn.disabled = !matches;
    return el("td", {}, actionBtn);
  }

  function buildErpRow(group, f, gIdx, fIdx, hasFacturas) {
    const disId = hasText(group?.DisId) ? group.DisId.trim() : "";
    const disDetId = group?.DisDetId ?? "—";
    const adjName =
      (group?.adjuntos || [])
        .map((a) => a.AdjDisNom?.trim())
        .filter(Boolean)
        .join(", ") || "—";
    const isActive =
      gIdx === state.activeGroupIndex &&
      (!hasFacturas || fIdx === state.activeFacturaIndex);

    const row = el("tr", {
      className: isActive ? "is-active" : "",
      onClick: () =>
        gIdx !== state.activeGroupIndex
          ? displayGroup(gIdx, fIdx)
          : hasFacturas && displaySoapDocumento(group, fIdx),
    });

    row.append(
      el(
        "td",
        {},
        el("span", { className: "source-badge", text: `#${disDetId}` }),
      ),
      makeCopyIdCell(disId, "DisId"),
      el(
        "td",
        {},
        el("span", { className: "source-badge base64", text: adjName }),
      ),
    );

    if (!f) {
      row.append(...buildNoInvoiceCells(group));
      return row;
    }

    const firma = String(f.Firma || "")
      .trim()
      .toUpperCase();
    const firmaVariant =
      firma === "S" ? "base64" : firma === "N" ? "empty" : "";
    const firmaText =
      firma === "S"
        ? "S · Firmado"
        : firma === "N"
          ? "N · Sin firma"
          : firma || "—";
    const fecRaw = hasText(f.DisDetFirFecCre) ? f.DisDetFirFecCre.trim() : "";
    const fecText =
      !fecRaw || fecRaw.startsWith("1753-01-01")
        ? "Sin fecha"
        : fecRaw.replace("T", " ").slice(0, 19);

    row.append(
      makeCopyIdCell(f.DisDetFacFacSec, "DisDetFacFacSec"),
      el("td", {
        className: "mono-cell",
        text: hasText(f.FacNro) ? f.FacNro.trim() : "—",
      }),
      el(
        "td",
        {},
        el("span", {
          className: `source-badge ${firmaVariant}`,
          text: firmaText,
        }),
      ),
      el("td", {
        className: fecText === "Sin fecha" ? "muted-cell" : "mono-cell",
        title: fecRaw ? `Valor ERP: ${fecRaw}` : "",
        text: fecText,
      }),
      el("td", {
        className: hasText(f.DisDetFirUsuCre) ? "" : "muted-cell",
        text: hasText(f.DisDetFirUsuCre)
          ? f.DisDetFirUsuCre.trim()
          : "Sin usuario",
      }),
      buildDocUrlCell(f),
      buildSignatureActionCell(group, f, disId),
    );
    return row;
  }

  function renderErpResponseTable() {
    const groups = state.erp?.data || [];
    if (!groups.length) {
      clearErpTable("No existen registros de dispensación para mostrar.");
      return;
    }

    const totalFacturas = groups.reduce(
      (n, g) => n + (g.facturas?.length || 0),
      0,
    );
    setBadge(
      dom.erpTableSummary,
      `DisDetNro: ${state.erp.DisDetNro || "—"} · Grupos: ${state.erp.total ?? groups.length} · Facturas: ${totalFacturas}`,
      "drive",
    );
    dom.erpResponseTableBody.replaceChildren();

    groups.forEach((group, gIdx) => {
      const facturas = Array.isArray(group?.facturas) ? group.facturas : [];
      const rows = facturas.length ? facturas : [null];
      rows.forEach((f, fIdx) => {
        dom.erpResponseTableBody.appendChild(
          buildErpRow(group, f, gIdx, fIdx, facturas.length > 0),
        );
      });
    });

    if (state.erp)
      dom.erpJsonPreview.textContent = JSON.stringify(state.erp, null, 2);
  }

  function displaySoapDocumento(group, facturaIndex) {
    const facturas = Array.isArray(group?.facturas) ? group.facturas : [];
    state.activeFacturaIndex = facturaIndex;
    renderChipList(
      dom.soapSelector,
      facturas,
      facturaIndex,
      (it, i) => it.FacNro || `Factura ${i + 1}`,
      (i) => displaySoapDocumento(group, i),
    );
    renderErpResponseTable();

    const factura = facturas[facturaIndex];
    if (!factura && hasText(group?.FacturasError)) {
      // The invoice lookup was skipped (missing key): never present it as "no invoices".
      setBadge(dom.soapSourceBadge, "Consulta omitida", "empty");
      clearViewer(dom.soapViewer, dom.soapDownloadLink, group.FacturasError.trim());
      return "error";
    }
    if (!factura) {
      setBadge(dom.soapSourceBadge, "Sin factura", "empty");
      clearViewer(dom.soapViewer, dom.soapDownloadLink, NO_INVOICES_MSG);
      return "none";
    }

    const facNro = factura.FacNro || "N/A";
    if (factura.DocumentoError) {
      setBadge(dom.soapSourceBadge, `Error SOAP (${facNro})`, "empty");
      clearViewer(dom.soapViewer, dom.soapDownloadLink, factura.DocumentoError);
      return "error";
    }

    const docUrl = safeHttpUrl(factura.DocumentoUrl);
    if (!docUrl) {
      setBadge(dom.soapSourceBadge, `Sin PDF (${facNro})`, "empty");
      clearViewer(
        dom.soapViewer,
        dom.soapDownloadLink,
        `No existe un documento generado en el ERP para la factura ${facNro}.`,
      );
      return "none";
    }

    setBadge(dom.soapSourceBadge, `SOAP · ${facNro}`, "drive");
    clearViewer(dom.soapViewer, dom.soapDownloadLink);
    dom.soapDownloadLink.href = docUrl;
    dom.soapDownloadLink.hidden = false;
    dom.soapViewer.appendChild(
      el("iframe", {
        className: "doc-viewer-frame",
        src: docUrl,
        title: `Documento ERP ${facNro}`,
      }),
    );
    return "soap";
  }

  function displayGroup(groupIndex, facturaIndex = 0) {
    const groups = state.erp?.data || [];
    const group = groups[groupIndex];
    if (!group) return;

    state.activeGroupIndex = groupIndex;
    renderChipList(
      dom.grupoSelector,
      groups,
      groupIndex,
      (it, i) => `Detalle #${it.DisDetId ?? i + 1}`,
      (i) => displayGroup(i),
    );

    const primaryKind = displayPrimaryAdjunto(group, 0);
    const soapKind = displaySoapDocumento(group, facturaIndex);
    dom.adjuntoResultsPanel.hidden = false;
    dom.erpTablePanel.hidden = false;

    if (primaryKind === "none" && soapKind === "none") {
      setStatus(dom.adjuntoStatus, EMPTY_ATTACHMENT_MSG, "warning");
    } else if (primaryKind === "error" || soapKind === "error") {
      setStatus(
        dom.adjuntoStatus,
        "Consulta completada con advertencias en uno de los documentos.",
        "warning",
      );
    } else {
      setStatus(
        dom.adjuntoStatus,
        "Documentos recuperados correctamente.",
        "success",
      );
    }
  }

  async function lookupErp(event) {
    event.preventDefault();
    const disDetNro = dom.disDetNroInput.value.trim();
    if (!disDetNro) {
      setStatus(
        dom.adjuntoStatus,
        "Ingresa un valor válido para DisDetNro.",
        "warning",
      );
      return;
    }

    // A new query invalidates the previous one, any upload in flight and the extracted signature.
    const generation = ++state.queryGeneration;
    state.uploadGeneration += 1;
    state.signature = null;
    releaseArtifacts();
    dom.resultsPanel.hidden = true;
    dom.resultImages.replaceChildren();
    setErpLoading(true);
    clearViewer(dom.adjuntoViewer, dom.adjuntoDownloadLink, "", true);
    clearViewer(dom.soapViewer, dom.soapDownloadLink);
    clearErpTable();
    dom.adjuntoResultsPanel.hidden = true;
    dom.erpTablePanel.hidden = true;
    dom.btnProcessDispensa.hidden = true;
    state.dispensaAdjunto = null;
    state.dispensaPdfBlob = null;
    state.erp = null;
    setStatus(dom.adjuntoStatus, `Consultando ${disDetNro}...`, "info");

    try {
      const res = await apiFetch(
        `${erpApiBase}/api/v1/erp/dispensaciones/${encodeURIComponent(disDetNro)}/completa`,
      );
      const payload = await res.json().catch(() => ({}));
      if (generation !== state.queryGeneration) return;
      if (!res.ok)
        throw new Error(
          formatDetail(payload?.detail, "Error consultando el endpoint de dispensación."),
        );

      state.erp = {
        DisDetNro: payload.DisDetNro || disDetNro,
        total: Number(payload.total) || 0,
        data: Array.isArray(payload.data) ? payload.data : [],
      };

      if (!state.erp.data.length) {
        dom.grupoSelector.hidden = true;
        dom.adjuntoSelector.hidden = true;
        dom.soapSelector.hidden = true;
        setBadge(dom.adjuntoSourceBadge, "Sin adjunto", "empty");
        setBadge(dom.soapSourceBadge, "Sin factura", "empty");
        clearViewer(dom.adjuntoViewer, dom.adjuntoDownloadLink, EMPTY_ATTACHMENT_MSG, true);
        clearViewer(dom.soapViewer, dom.soapDownloadLink, NO_INVOICES_MSG);
        clearErpTable(EMPTY_ATTACHMENT_MSG);
        dom.erpJsonPreview.textContent = JSON.stringify(payload, null, 2);
        dom.adjuntoResultsPanel.hidden = false;
        dom.erpTablePanel.hidden = false;
        setStatus(dom.adjuntoStatus, EMPTY_ATTACHMENT_MSG, "warning");
        return;
      }

      displayGroup(0);
    } catch (error) {
      if (generation !== state.queryGeneration) return;
      console.error(error);
      const msg =
        error instanceof TypeError
          ? `No se pudo conectar con ${erpApiBase}/api/v1/erp/dispensaciones/${encodeURIComponent(disDetNro)}/completa.`
          : error.message;
      setStatus(dom.adjuntoStatus, `Error: ${msg}`, "error");
      showToast(`Error consultando ERP: ${msg}`, "warning");
    } finally {
      if (generation === state.queryGeneration) setErpLoading(false);
    }
  }

  async function resolveDispensaPdfFile() {
    const adjunto = state.dispensaAdjunto;
    if (!adjunto)
      throw new Error(
        "No hay un documento PDF adjunto disponible para procesar.",
      );

    const safeTag = (state.dispensaLabel || "ADJUNTO").replace(/\s+/g, "_");
    const baseName = `${state.erp?.DisDetNro || "adjunto"}_${safeTag}.pdf`;
    const source = resolveAttachmentSource(adjunto);

    if (source.type === "base64") {
      const { blob, mimeType } = state.dispensaPdfBlob
        ? { blob: state.dispensaPdfBlob, mimeType: "application/pdf" }
        : decodeBase64Document(source.value);
      if (mimeType !== "application/pdf")
        throw new Error(
          "El adjunto DISPENSA en Base64 no corresponde a un PDF.",
        );
      return new File([blob], baseName, { type: "application/pdf" });
    }

    if (source.type === "drive") {
      const fileId = extractDriveFileId(source.value);
      const res = await apiFetch(
        `${apiBase}/api/v1/documents/drive/${encodeURIComponent(fileId)}`,
      );
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(
          formatDetail(
            err?.detail,
            `Error (${res.status}) descargando el PDF DISPENSA desde Google Drive.`,
          ),
        );
      }
      const blob = await res.blob();
      const head = new Uint8Array(await blob.slice(0, 5).arrayBuffer());
      if (detectMime(head) !== "application/pdf") {
        throw new Error(
          "El archivo descargado desde Google Drive no es un PDF válido.",
        );
      }
      return new File([blob], baseName, { type: "application/pdf" });
    }

    throw new Error("El registro DISPENSA no contiene documento adjunto.");
  }

  const PNG_REJECTION_MESSAGES = {
    invalid_png_format: "La extracción no produjo una imagen PNG válida.",
    png_write_failed: "No se pudo guardar y verificar la firma extraída.",
    insufficient_resolution:
      "La región extraída no cumple la resolución mínima de firma.",
    missing_transparency:
      "La extracción no generó fondo transparente válido.",
    empty_or_faint_ink:
      "No se encontró tinta manuscrita suficiente dentro de la región.",
    residual_line_or_noise:
      "Solo se detectó una línea residual o ruido, sin trazos de firma.",
  };

  function describePipelineOutcome(data, fileName) {
    const label = fileName || data.filename || "documento";
    const status = data.status;

    if (status === "DOCUMENT_REJECTED") {
      return {
        tone: "warning",
        message:
          data.error ||
          "Documento rechazado: solo se procesan Acta de Entrega o Acta de Momentos.",
      };
    }

    if (
      status === "ERROR" ||
      status === "PROCESSING_ERROR" ||
      status === "UNSUPPORTED_DOCUMENT"
    ) {
      return {
        tone: "error",
        message: data.error || "Error procesando el PDF.",
      };
    }

    if (status === "EXTRACTION_REJECTED") {
      const reasons = (data.rejected_extractions || []).map((item) =>
        item.rejection_reason === "out_of_form_region"
          ? "Los trazos detectados estaban fuera del área de firma del acta."
          : PNG_REJECTION_MESSAGES[item.png_validation?.reason],
      ).filter(Boolean);
      return {
        tone: "warning",
        message: [...new Set(reasons)].join(" ") || "La extracción de firma fue rechazada por validación.",
      };
    }

    if (status === "NO_SIGNATURE") {
      const pngReason =
        data.png_validation?.is_valid === false
          ? PNG_REJECTION_MESSAGES[data.png_validation.reason]
          : null;
      return {
        tone: "warning",
        message:
          pngReason ||
          "No se detectó una firma manuscrita válida en el documento.",
      };
    }

    if (status === "UNCERTAIN") {
      return {
        tone: "warning",
        message: "Se detectaron trazos o marcas sin firma confirmada.",
      };
    }

    if (status === "LOW_QUALITY_DOCUMENT") {
      return {
        tone: "warning",
        message: "Documento con baja calidad visual; no se confirmó firma.",
      };
    }

    return {
      tone: "success",
      message: `Análisis completado (${label}).`,
    };
  }

  const RESULT_STATUS_BADGES = {
    SIGNATURE_FOUND: ["Completado", "success"],
    NO_SIGNATURE: ["Sin firma", "warning"],
    DOCUMENT_REJECTED: ["Rechazado", "danger"],
    EXTRACTION_REJECTED: ["Rechazado", "danger"],
    LOW_QUALITY_DOCUMENT: ["Baja calidad", "warning"],
    UNCERTAIN: ["Incierto", "warning"],
  };

  function makeCheckIcon() {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2.2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "m5 13 4 4L19 7");
    svg.appendChild(path);
    return svg;
  }

  // --- Pipeline results & upload ---------------------------------------------

  function updateResultStatusBadge(status) {
    if (!dom.resultStatusBadge) return;
    const badgeMeta = RESULT_STATUS_BADGES[status];
    if (!badgeMeta) {
      dom.resultStatusBadge.hidden = true;
      return;
    }
    dom.resultStatusBadge.textContent = badgeMeta[0];
    dom.resultStatusBadge.className = `status-pill ${badgeMeta[1]}`;
    dom.resultStatusBadge.hidden = false;
  }

  function buildArtifactCard(label, kindClass, metaText, strongMeta) {
    const img = el("img", { alt: label, loading: "lazy" });
    const headChildren = [el("span", { text: label })];
    if (metaText) {
      headChildren.push(
        el("span", {
          className: strongMeta ? "artifact-meta artifact-meta-strong" : "artifact-meta",
          text: metaText,
        }),
      );
    }
    const figure = el(
      "figure",
      { className: `artifact ${kindClass}` },
      el("div", { className: "artifact-head" }, ...headChildren),
      img,
    );
    return { figure, img };
  }

  function buildSignatureSummaryCard(data) {
    const count = Array.isArray(data.extracted_signatures)
      ? data.extracted_signatures.length || 1
      : 1;
    const pageNum = (Number(data.page_index) || 0) + 1;
    const tags = [];
    if (typeof data.quality_score === "number" && data.quality_score > 0) {
      tags.push(
        el("span", {
          className: "source-badge base64",
          text: `Calidad ${(data.quality_score * 100).toFixed(0)}%`,
        }),
      );
    }
    if (data.document_type) {
      tags.push(el("span", { className: "source-badge", text: data.document_type }));
    }
    if (typeof data.processing_time_ms === "number" && data.processing_time_ms >= 0) {
      tags.push(
        el("span", {
          className: "status-pill",
          text: `${Math.round(data.processing_time_ms)} ms`,
        }),
      );
    }
    return el(
      "div",
      { className: "artifact artifact-summary" },
      el("span", { className: "summary-icon-badge" }, makeCheckIcon()),
      el("p", { className: "summary-title", text: "Firma identificada" }),
      el("p", {
        className: "summary-detail",
        text: `${count} ${count === 1 ? "región detectada" : "regiones detectadas"} en la página ${pageNum}`,
      }),
      ...(tags.length ? [el("div", { className: "summary-tags" }, ...tags)] : []),
    );
  }

  function renderResults(payload, origin = null) {
    releaseArtifacts();
    const generation = artifactGeneration;
    const data = Array.isArray(payload.results)
      ? payload.results[0] || {}
      : payload;
    state.signature = data.segmented_image_url
      ? { url: data.segmented_image_url, origin }
      : null;

    updateResultStatusBadge(data.status);

    const docTag = data.document_type ? ` [${data.document_type}]` : "";
    const pageTag =
      Number(data.total_pages) > 1
        ? ` · pág. ${(Number(data.page_index) || 0) + 1}/${data.total_pages}`
        : "";
    dom.resultFilename.textContent = `${data.filename || ""}${docTag}${pageTag}`;
    dom.resultImages.replaceChildren();

    const confMeta =
      typeof data.confidence === "number" && data.confidence > 0
        ? `Confianza ${(data.confidence * 100).toFixed(1)}%`
        : "";
    const artifacts = [
      ["Firma segmentada", data.segmented_image_url, "artifact-signature", confMeta, true],
      ["Máscara de detección", data.mask_url, "artifact-mask", "BINARIA", false],
      ["Debug", data.debug_image_url, "artifact-debug", "DEBUG", false],
    ].filter(([, url]) => Boolean(url));
    const missingOutcome = !data.segmented_image_url
      ? describePipelineOutcome(data)
      : null;

    if (!artifacts.length) {
      dom.resultImages.appendChild(
        el("p", {
          className: "doc-viewer-empty",
          text:
            missingOutcome?.message ||
            "No se generaron artefactos para este documento.",
        }),
      );
    } else {
      if (missingOutcome) {
        dom.resultImages.appendChild(
          el(
            "figure",
            { className: "artifact artifact-signature" },
            el("div", { className: "artifact-head" }, el("span", { text: "Firma segmentada" })),
            el("p", {
              className: "doc-viewer-empty",
              text: missingOutcome.message,
            }),
          ),
        );
      }
      artifacts.forEach(([label, url, kindClass, metaText, strongMeta]) => {
        const { figure, img } = buildArtifactCard(label, kindClass, metaText, strongMeta);
        dom.resultImages.appendChild(figure);
        void loadArtifact(url, img, generation);
      });
      if (data.segmented_image_url && !data.debug_image_url) {
        dom.resultImages.appendChild(buildSignatureSummaryCard(data));
      }
    }

    dom.resultsPanel.hidden = false;
    if (state.erp?.data?.length) renderErpResponseTable();
    return data;
  }

  async function submitPdfToPipeline(
    file,
    {
      statusTarget = dom.adjuntoStatus,
      successToast = "PDF procesado correctamente.",
      cameraTriggered = false,
    } = {},
  ) {
    const formData = new FormData();
    formData.append("files", file);

    // Bound at the start: the operator may query another dispensation while this runs.
    const origin = activeOrigin();
    const generation = ++state.uploadGeneration;
    beginUploadLock(cameraTriggered);
    state.signature = null;
    releaseArtifacts();
    if (state.erp?.data?.length) renderErpResponseTable();
    dom.resultsPanel.hidden = true;
    if (statusTarget)
      setStatus(
        statusTarget,
        `Subiendo y analizando ${file.name} en el pipeline...`,
        "info",
      );

    try {
      const res = await apiFetch(`${apiBase}/api/v1/documents/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await res.json().catch(() => ({}));
      if (generation !== state.uploadGeneration) return; // superseded: drop the stale answer
      if (!res.ok) throw new Error(formatDetail(payload.detail, "Error del servidor"));

      const result = renderResults(payload, origin);
      const outcome = describePipelineOutcome(result, file.name);
      if (outcome.tone === "error") throw new Error(outcome.message);

      if (statusTarget) setStatus(statusTarget, outcome.message, outcome.tone);
      showToast(
        outcome.tone === "success" ? successToast : outcome.message,
        outcome.tone,
      );
    } catch (error) {
      if (generation !== state.uploadGeneration) return;
      console.error(error);
      if (statusTarget)
        setStatus(statusTarget, `Error: ${error.message}`, "error");
      showToast(`Error al procesar: ${error.message}`, "warning");
    } finally {
      endUploadLock();
    }
  }

  function buildPdfFromJpeg(jpegBytes, width, height) {
    const enc = new TextEncoder();
    const ptW = +((width * 72) / 200).toFixed(2);
    const ptH = +((height * 72) / 200).toFixed(2);
    const content = `q\n${ptW} 0 0 ${ptH} 0 0 cm\n/Im0 Do\nQ\n`;
    const chunks = [];
    const offsets = [];
    let length = 0;

    const pushBytes = (bytes) => {
      chunks.push(bytes);
      length += bytes.length;
    };
    const pushText = (text) => pushBytes(enc.encode(text));
    const startObj = (id) => {
      offsets[id] = length;
      pushText(`${id} 0 obj\n`);
    };

    pushText("%PDF-1.4\n");
    startObj(1);
    pushText("<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    startObj(2);
    pushText("<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    startObj(3);
    pushText(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${ptW} ${ptH}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>\nendobj\n`,
    );
    startObj(4);
    pushText(
      `<< /Type /XObject /Subtype /Image /Width ${width} /Height ${height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpegBytes.length} >>\nstream\n`,
    );
    pushBytes(jpegBytes);
    pushText("\nendstream\nendobj\n");
    startObj(5);
    pushText(
      `<< /Length ${content.length} >>\nstream\n${content}endstream\nendobj\n`,
    );

    const xrefOffset = length;
    pushText("xref\n0 6\n0000000000 65535 f \n");
    for (let id = 1; id <= 5; id++) {
      pushText(`${String(offsets[id]).padStart(10, "0")} 00000 n \n`);
    }
    pushText(
      `trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`,
    );

    return new Blob(chunks, { type: "application/pdf" });
  }

  async function captureCameraToPipeline() {
    const width = dom.video.videoWidth;
    const height = dom.video.videoHeight;
    if (!state.isDetecting || !width || !height) {
      return showToast(
        "La cámara aún no tiene un frame disponible para capturar.",
        "warning",
      );
    }

    beginUploadLock(true);
    try {
      dom.captureCanvas.width = width;
      dom.captureCanvas.height = height;
      captureCtx.drawImage(dom.video, 0, 0, width, height);

      const jpegBlob = await new Promise((resolve) =>
        dom.captureCanvas.toBlob(resolve, "image/jpeg", 0.94),
      );
      if (!jpegBlob) {
        return showToast(
          "No se pudo capturar la imagen de la cámara.",
          "warning",
        );
      }

      const jpegBytes = new Uint8Array(await jpegBlob.arrayBuffer());
      const pdfBlob = buildPdfFromJpeg(jpegBytes, width, height);
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      const file = new File([pdfBlob], `camara_${stamp}.pdf`, {
        type: "application/pdf",
      });

      await submitPdfToPipeline(file, {
        statusTarget: null,
        successToast: "Captura de cámara procesada correctamente.",
        cameraTriggered: true,
      });
    } catch (error) {
      console.error(error);
      showToast(`Error al capturar: ${error.message}`, "warning");
    } finally {
      endUploadLock();
    }
  }

  async function processDispensaPdf() {
    beginUploadLock();
    setStatus(
      dom.adjuntoStatus,
      `Preparando ${state.dispensaLabel || "el PDF"} para enviarlo al pipeline...`,
      "info",
    );
    try {
      await submitPdfToPipeline(await resolveDispensaPdfFile());
    } catch (error) {
      console.error(error);
      setStatus(dom.adjuntoStatus, `Error: ${error.message}`, "error");
      showToast(error.message, "warning");
    } finally {
      endUploadLock();
    }
  }

  // Live Camera
  function clearLiveTimers() {
    clearTimeout(state.sendTimer);
    clearTimeout(state.slowTimer);
    clearInterval(state.sceneTimer);
    state.sendTimer = state.slowTimer = state.sceneTimer = null;
  }

  function readSceneSignature(source) {
    if (!source) return null;
    sceneCtx.drawImage(source, 0, 0, sceneCanvas.width, sceneCanvas.height);
    const px = sceneCtx.getImageData(
      0,
      0,
      sceneCanvas.width,
      sceneCanvas.height,
    ).data;
    return Uint8Array.from(
      { length: sceneCanvas.width * sceneCanvas.height },
      (_, i) =>
        Math.round(
          px[i * 4] * 0.299 + px[i * 4 + 1] * 0.587 + px[i * 4 + 2] * 0.114,
        ),
    );
  }

  function checkSceneChange() {
    const current = readSceneSignature(dom.video);
    if (!state.overlayHasDetections || !state.renderedSceneSig || !current) {
      state.sceneHits = 0;
      return;
    }
    const avgDiff =
      current.reduce(
        (sum, v, i) => sum + Math.abs(v - state.renderedSceneSig[i]),
        0,
      ) / current.length;
    if (avgDiff < 28) {
      state.sceneHits = 0;
      return;
    }
    if (++state.sceneHits < 2) return;

    overlayCtx.clearRect(0, 0, dom.overlay.width, dom.overlay.height);
    state.overlayHasDetections = false;
    state.renderedSceneSig = current;
    state.sceneHits = 0;
    if (state.frameInFlight) state.sceneChangedInFlight = true;
    setStatus(
      dom.statusText,
      "Cambio de documento detectado. Analizando frame fresco...",
      "info",
    );
    scheduleNextFrame(0);
  }

  function syncVideoCanvasSize() {
    const { videoWidth, videoHeight } = dom.video;
    if (!videoWidth || !videoHeight) return false;
    if (dom.captureCanvas.width !== videoWidth || dom.captureCanvas.height !== videoHeight) {
      dom.overlay.width = dom.captureCanvas.width = videoWidth;
      dom.overlay.height = dom.captureCanvas.height = videoHeight;
    }
    return true;
  }

  function scheduleNextFrame(delayMs = 60) {
    if (
      !state.isDetecting ||
      state.socket?.readyState !== WebSocket.OPEN ||
      state.frameInFlight ||
      state.sendTimer
    )
      return;
    state.sendTimer = setTimeout(() => {
      state.sendTimer = null;
      if (
        !state.isDetecting ||
        state.socket?.readyState !== WebSocket.OPEN ||
        state.frameInFlight
      )
        return;
      if (!syncVideoCanvasSize()) {
        scheduleNextFrame(120);
        return;
      }
      captureCtx.drawImage(
        dom.video,
        0,
        0,
        dom.captureCanvas.width,
        dom.captureCanvas.height,
      );
      state.pendingSceneSig = readSceneSignature(dom.captureCanvas);
      try {
        state.frameInFlight = true;
        state.socket.send(dom.captureCanvas.toDataURL("image/jpeg", 0.7));
        clearTimeout(state.slowTimer);
        state.slowTimer = setTimeout(() => {
          if (
            state.frameInFlight &&
            performance.now() - state.lastResponseAt >= 1600
          ) {
            setStatus(dom.statusText, "Procesando frame actual...", "info");
          }
        }, 1600);
      } catch (error) {
        console.error("Could not send live frame.", error);
        state.frameInFlight = false;
        clearTimeout(state.slowTimer);
        scheduleNextFrame(300);
      }
    }, delayMs);
  }

  function drawDetections(detections) {
    overlayCtx.clearRect(0, 0, dom.overlay.width, dom.overlay.height);
    detections.forEach(
      ({ bbox: [x, y, w, h], class: cls, confidence, polygon }) => {
        const label = `${cls} ${(confidence * 100).toFixed(1)}%`;
        overlayCtx.strokeStyle = "#6c4df6";
        overlayCtx.lineWidth = 3;
        overlayCtx.strokeRect(x, y, w, h);

        overlayCtx.font = "16px Inter, Arial";
        const textW = overlayCtx.measureText(label).width;
        overlayCtx.fillStyle = "#6c4df6";
        overlayCtx.fillRect(x, Math.max(0, y - 26), textW + 12, 26);
        overlayCtx.fillStyle = "#fff";
        overlayCtx.fillText(label, x + 6, Math.max(18, y - 8));

        if (polygon?.length) {
          overlayCtx.beginPath();
          overlayCtx.moveTo(polygon[0][0], polygon[0][1]);
          polygon.slice(1).forEach(([px, py]) => overlayCtx.lineTo(px, py));
          overlayCtx.closePath();
          overlayCtx.fillStyle = "rgba(108, 77, 246, 0.22)";
          overlayCtx.fill();
        }
      },
    );
  }

  function renderLiveResponse(res) {
    const detections = res.detections || [];
    const status = res.live_status || "ANALYZING";
    const [label, tone] = LIVE_STATUS_META[status] || ["Analizando", "muted"];
    const qText =
      typeof res.quality?.quality_score === "number"
        ? ` - calidad ${(res.quality.quality_score * 100).toFixed(0)}%`
        : "";

    setStatus(
      dom.statusText,
      `${label} - aceptadas: ${detections.length} - pendientes: ${res.pending_detections?.length || 0} - suprimidas: ${res.suppressed_detections?.length || 0}${qText}`,
      tone,
    );
    drawDetections(detections);
    state.overlayHasDetections = detections.length > 0;
    state.renderedSceneSig = state.pendingSceneSig || state.renderedSceneSig;
    state.pendingSceneSig = null;
    state.sceneHits = 0;

    if (
      !dom.toggleNotifs.checked ||
      !["SIGNATURE_FOUND", "DOCUMENT_FOUND"].includes(status)
    )
      return;
    const classes = detections.map((d) => d.class?.toLowerCase());
    if (classes.includes("acta_entrega") || classes.includes("acta_momentos")) {
      const docLabel = classes.includes("acta_momentos")
        ? "Acta_Momentos"
        : "Acta_Entrega";
      showToast(
        classes.includes("firma")
          ? `Documento completo: ${docLabel} y Firma detectadas.`
          : `${docLabel} detectada sin Firma.`,
        classes.includes("firma") ? "success" : "warning",
      );
    }
  }

  function connectWebSocket() {
    setStatus(dom.statusText, "Conectando al WebSocket...", "info");
    const target = new URL(wsUrl);
    const socket = new WebSocket(target.href);
    state.socket = socket;

    socket.addEventListener("open", () => {
      if (state.socket !== socket) return;
      setStatus(dom.statusText, "Conectado. Analizando frames...", "success");
      state.frameInFlight = false;
      state.lastResponseAt = performance.now();
      clearInterval(state.sceneTimer);
      state.sceneTimer = setInterval(() => {
        if (state.isDetecting && dom.video.videoWidth) checkSceneChange();
      }, 180);
      scheduleNextFrame(0);
    });

    socket.addEventListener("message", (event) => {
      if (state.socket !== socket) return;
      state.frameInFlight = false;
      clearTimeout(state.slowTimer);
      const res = JSON.parse(event.data);
      if (res.error) {
        setStatus(dom.statusText, res.error, "warning");
        return scheduleNextFrame(300);
      }
      if (state.sceneChangedInFlight) {
        state.sceneChangedInFlight = false;
        state.pendingSceneSig = null;
        setStatus(
          dom.statusText,
          "Cambio de documento detectado. Analizando frame fresco...",
          "info",
        );
        return scheduleNextFrame(0);
      }
      state.lastResponseAt = performance.now();
      renderLiveResponse(res);
      scheduleNextFrame();
    });

    socket.addEventListener("close", () => {
      if (state.socket !== socket) return;
      if (state.isDetecting)
        setStatus(dom.statusText, "WebSocket desconectado.", "warning");
      clearLiveTimers();
      state.frameInFlight = false;
    });

    socket.addEventListener("error", (err) => {
      if (state.socket !== socket) return;
      console.error("WebSocket error:", err);
      setStatus(dom.statusText, "Error de conexión WebSocket.", "error");
    });
  }

  function setCameraActive(active) {
    state.isDetecting = active;
    dom.videoContainer.hidden = !active;
    dom.btnCaptureCamera.hidden = !active;
    dom.btnCamera.textContent = active ? "Detener cámara" : "Activar cámara";
    dom.btnCamera.classList.toggle("danger", active);
    dom.btnCamera.classList.toggle("secondary", !active);
  }

  function stopCamera(message = "Cámara detenida.") {
    state.stream?.getTracks().forEach((t) => t.stop());
    state.stream = null;
    state.socket?.close();
    state.socket = null;
    clearLiveTimers();
    state.frameInFlight =
      state.sceneChangedInFlight =
      state.overlayHasDetections =
        false;
    state.pendingSceneSig = state.renderedSceneSig = null;
    state.sceneHits = 0;
    dom.video.srcObject = null;
    overlayCtx.clearRect(0, 0, dom.overlay.width, dom.overlay.height);
    setCameraActive(false);
    setStatus(dom.statusText, message, "muted");
  }

  async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setStatus(
        dom.statusText,
        "El navegador no soporta acceso a cámara.",
        "error",
      );
      return showToast("El navegador no soporta acceso a cámara.", "warning");
    }

    try {
      setStatus(dom.statusText, "Buscando cámara disponible...", "info");
      const devices = await navigator.mediaDevices
        .enumerateDevices()
        .catch(() => []);
      if (devices.length && !devices.some((d) => d.kind === "videoinput")) {
        throw new DOMException(
          "No video input devices found.",
          "NotFoundError",
        );
      }

      const presets = [
        {
          video: {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            facingMode: { ideal: "environment" },
          },
          audio: false,
        },
        {
          video: { width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        },
        { video: true, audio: false },
      ];
      let stream = null;
      let lastErr = null;
      for (const opt of presets) {
        try {
          stream = await navigator.mediaDevices.getUserMedia(opt);
          break;
        } catch (err) {
          lastErr = err;
          if (
            !["OverconstrainedError", "ConstraintNotSatisfiedError"].includes(
              err.name,
            )
          )
            break;
        }
      }
      if (!stream) throw lastErr;

      state.stream = stream;
      dom.video.srcObject = stream;
      setCameraActive(true);
      connectWebSocket();
    } catch (error) {
      console.error(error);
      const msg =
        CAMERA_ERRORS[error.name] || "No fue posible acceder a la cámara.";
      stopCamera(msg);
      setStatus(dom.statusText, msg, "error");
      showToast(msg, "warning");
    }
  }

  // --- Events & lifecycle ----------------------------------------------------

  const RAIL_HIDDEN_HINTS = {
    "#resultsPanel": {
      message: "Primero procesa o sube un documento para ver el resultado.",
      focus: () => dom.disDetNroInput?.focus(),
    },
    "#erpTablePanel": {
      message: "Primero consulta una dispensación en el ERP.",
      focus: () => dom.disDetNroInput?.focus(),
    },
  };

  const railLinks = Array.from(
    document.querySelectorAll?.(".rail-nav .rail-link") || [],
  );
  function setActiveRailLink(activeLink) {
    railLinks.forEach((link) => {
      const current = link === activeLink;
      link.classList.toggle("is-active", current);
      if (current) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }

  railLinks.forEach((link) => {
    link.addEventListener("click", (event) => {
      const hash = link.getAttribute("href") || "";
      const targetId = hash.startsWith("#") ? hash.slice(1) : "";
      const target = targetId ? $(targetId) : null;
      if (!target) return;
      event.preventDefault();
      if (target.hidden) {
        const hint = RAIL_HIDDEN_HINTS[hash];
        if (hint) {
          showToast(hint.message, "info");
          hint.focus();
        }
        return;
      }
      setActiveRailLink(link);
      target.scrollIntoView?.({ behavior: "smooth", block: "start" });
    });
  });

  dom.adjuntoForm.addEventListener("submit", lookupErp);
  dom.btnProcessDispensa.addEventListener("click", processDispensaPdf);
  dom.pdfInput.addEventListener("change", async () => {
    const file = dom.pdfInput.files?.[0];
    dom.pdfInput.value = "";
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      return showToast("Selecciona un archivo PDF válido.", "warning");
    }
    await submitPdfToPipeline(file);
  });
  dom.btnToggleErpJson.addEventListener("click", () => {
    const show = dom.erpJsonPreview.hidden;
    dom.erpJsonPreview.hidden = !show;
    dom.btnToggleErpJson.textContent = show ? "Ocultar JSON" : "Ver JSON";
  });
  dom.btnCamera.addEventListener("click", () =>
    state.isDetecting ? stopCamera() : startCamera(),
  );
  dom.btnCaptureCamera.addEventListener("click", captureCameraToPipeline);
  dom.video.addEventListener("loadedmetadata", () => {
    syncVideoCanvasSize();
    scheduleNextFrame(0);
  });
  window.addEventListener("beforeunload", () => {
    releaseArtifacts();
    revokeAdjuntoUrl();
    stopCamera("");
  });
})();
