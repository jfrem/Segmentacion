"use strict";
// Runs app/interfaces/static/dev-ui.js against a minimal fake DOM, so console behaviour can be
// tested without a browser. Usage: node harness.cjs <scenario.json>  -> prints a JSON result.
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const SOURCE = fs.readFileSync(
  path.join(__dirname, "..", "..", "..", "app", "interfaces", "static", "dev-ui.js"),
  "utf8",
);

class FakeElement {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.listeners = {};
    this.attrs = {};
    this._text = "";
    this.hidden = false;
    this.className = "";
    this.style = {};
    this.dataset = {};
    this.value = "";
    this.disabled = false;
    this.files = [];
    this.classList = { add() {}, remove() {}, toggle() {}, contains: () => false };
  }
  get textContent() {
    return this._text + this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join("");
  }
  set textContent(value) {
    this._text = String(value);
    this.children = [];
  }
  append(...nodes) { this.children.push(...nodes); }
  appendChild(node) { this.children.push(node); return node; }
  replaceChildren(...nodes) { this._text = ""; this.children = nodes; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  removeEventListener() {}
  setAttribute(name, value) { this.attrs[name] = value; }
  removeAttribute(name) { delete this.attrs[name]; }
  getAttribute(name) { return this.attrs[name] ?? null; }
  remove() {}
  focus() {}
  querySelector() { return null; }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return { width: 0, height: 0 }; }
  getContext() {
    return new Proxy({}, { get: () => () => ({ data: [] }), set: () => true });
  }
}

function buildSandbox(scenario) {
  const elements = {};
  const document = {
    getElementById: (id) => (elements[id] ||= new FakeElement(id)),
    createElement: (tag) => new FakeElement(tag),
  };
  const window = {
    addEventListener() {},
    location: { protocol: "http:", origin: "http://localhost:8000", host: "localhost:8000" },
  };
  const sandbox = {
    document,
    window,
    sessionStorage: { getItem: () => "", setItem() {} },
    navigator: { mediaDevices: {} },
    URL,
    Blob,
    Headers,
    atob,
    TextDecoder,
    console,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    requestAnimationFrame: (fn) => setTimeout(fn, 0),
    WebSocket: class { close() {} },
    FormData: class { append() {} },
    fetch: async (url) => {
      const payload = scenario.responses[new URL(url, "http://localhost:8000").pathname];
      if (payload === undefined) return { ok: false, status: 404, json: async () => ({}) };
      return { ok: true, status: 200, json: async () => payload, headers: new Headers() };
    },
  };
  return { sandbox, elements };
}

async function main() {
  const scenario = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const { sandbox, elements } = buildSandbox(scenario);
  vm.runInNewContext(SOURCE, vm.createContext(sandbox), { filename: "dev-ui.js" });

  const input = document_(elements, "disDetNroInput");
  input.value = scenario.disDetNro;
  await elements.adjuntoForm.listeners.submit[0]({ preventDefault() {} });
  // The handler's promise has settled; this only drains microtasks and setImmediate callbacks.
  // It does NOT wait for timers: if rendering ever moves into a setTimeout or
  // requestAnimationFrame callback, wait on an explicit signal here instead.
  await new Promise((resolve) => setImmediate(resolve));

  const text = (id) => document_(elements, id).textContent;
  process.stdout.write(
    JSON.stringify({
      soapBadge: text("soapSourceBadge"),
      soapViewer: text("soapViewer"),
      status: text("adjuntoStatus"),
      table: text("erpResponseTableBody"),
    }),
  );
}

function document_(elements, id) {
  return (elements[id] ||= new FakeElement(id));
}

main().catch((error) => {
  process.stderr.write(String(error && error.stack ? error.stack : error));
  process.exit(1);
});
