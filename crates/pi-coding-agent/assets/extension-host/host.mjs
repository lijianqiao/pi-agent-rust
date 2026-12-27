// pi-agent-rust extension host.
//
// Runs one TypeScript/JavaScript extension written for the original pi
// (github.com/badlogic/pi-mono, MIT, Copyright (c) 2026 Earendil Inc.) and bridges its
// `ExtensionAPI` calls to the Rust agent over newline-delimited JSON-RPC on stdin/stdout.
//
// Usage: node --experimental-transform-types host.mjs <extension.ts>
//
// The protocol is described in crates/pi-coding-agent/src/extensions/process.rs.
// stdout carries only protocol lines; console output goes to stderr.

import { register } from "node:module";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { spawn } from "node:child_process";
import { EventEmitter } from "node:events";
import { randomUUID } from "node:crypto";

const extensionPath = process.argv[2];
const writeOut = process.stdout.write.bind(process.stdout);
for (const k of ["log", "info", "debug", "warn"]) console[k] = (...a) => console.error(...a);

// ---------------------------------------------------------------------------
// Virtual modules: the packages extensions import from pi.
// ---------------------------------------------------------------------------

const TYPEBOX = `
const OPT = Symbol.for("pi.optional");
const w = (s, o) => ({ ...s, ...(o || {}) });
export const Type = {
  Object(props, o) {
    const properties = {}, required = [];
    for (const [k, v] of Object.entries(props || {})) {
      const { [OPT]: opt, ...rest } = v;
      properties[k] = rest;
      if (!opt) required.push(k);
    }
    return w({ type: "object", properties, ...(required.length ? { required } : {}) }, o);
  },
  String: (o) => w({ type: "string" }, o),
  Number: (o) => w({ type: "number" }, o),
  Integer: (o) => w({ type: "integer" }, o),
  Boolean: (o) => w({ type: "boolean" }, o),
  Null: (o) => w({ type: "null" }, o),
  Any: (o) => w({}, o),
  Unknown: (o) => w({}, o),
  Array: (items, o) => w({ type: "array", items }, o),
  Tuple: (items, o) => w({ type: "array", prefixItems: items, minItems: items.length, maxItems: items.length }, o),
  Union: (anyOf, o) => w({ anyOf }, o),
  Intersect: (allOf, o) => w({ allOf }, o),
  Literal: (value, o) => w({ const: value, type: typeof value }, o),
  Enum: (e, o) => w({ enum: Object.values(e).filter((v) => typeof v !== "number" || !(String(v) in e) || typeof e[String(v)] !== "string") }, o),
  Record: (_k, v, o) => w({ type: "object", additionalProperties: v }, o),
  Optional: (s) => ({ ...s, [OPT]: true }),
  Readonly: (s) => s,
  Partial: (s) => ({ ...s, required: undefined }),
  Ref: (s) => s,
  Unsafe: (s) => s,
};
export const StringEnum = (values, o) => w({ type: "string", enum: [...values] }, o);
export default { Type };
`;

const PI_AI = `
${TYPEBOX}
export const uuidv7 = () => globalThis.crypto.randomUUID();
export function getModel() { return undefined; }
export function getModels() { return []; }
export function getProviders() { return []; }
export async function complete() { throw new Error("pi-ai complete() is not available to extensions in pi-agent-rust"); }
export async function completeSimple() { return complete(); }
export function stream() { throw new Error("pi-ai stream() is not available to extensions in pi-agent-rust"); }
export const streamSimple = stream;
`;

const PI_TUI = `
class Component { constructor(...a) { this.args = a; } render() { return []; } invalidate() {} }
export class Text extends Component {}
export class Box extends Component { addChild() {} }
export class Container extends Component { addChild() {} removeChild() {} clear() {} }
export class Spacer extends Component {}
export class Markdown extends Component {}
export class Input extends Component {}
export class Editor extends Component {}
export class SelectList extends Component {}
export class Loader extends Component {}
export const Key = new Proxy({}, { get: (_t, k) => String(k) });
export const matchesKey = () => false;
export const isKeyRelease = () => false;
export const decodePrintableKey = () => undefined;
const strip = (s) => String(s).replace(/\\x1b\\[[0-9;]*m/g, "");
export const visibleWidth = (s) => [...strip(s)].length;
export const truncateToWidth = (s, n, ell = "...") => { const t = strip(s); return [...t].length <= n ? s : [...t].slice(0, Math.max(0, n - ell.length)).join("") + ell; };
export const wrapTextWithAnsi = (s, n) => String(s).split("\\n");
`;

const PI_CODING_AGENT = `
${TYPEBOX}
export const defineTool = (t) => t;
export const isToolCallEventType = (name, e) => e.toolName === name;
for (const n of ["Bash","Read","Edit","Write","Grep","Find","Ls"]) {}
export const isBashToolResult = (e) => e.toolName === "bash";
export const isReadToolResult = (e) => e.toolName === "read";
export const isEditToolResult = (e) => e.toolName === "edit";
export const isWriteToolResult = (e) => e.toolName === "write";
export const isGrepToolResult = (e) => e.toolName === "grep";
export const isFindToolResult = (e) => e.toolName === "find";
export const isLsToolResult = (e) => e.toolName === "ls";
export const getAgentDir = () => process.env.PI_RS_AGENT_DIR || process.env.PI_CODING_AGENT_DIR || ((process.env.HOME || process.env.USERPROFILE || "") + "/.pi-rs/agent");
export const withFileMutationQueue = async (_p, fn) => fn();
export class CustomEditor {}
export class DynamicBorder {}
export const getSettingsListTheme = () => ({});
export const keyHint = (k, d) => k + " " + (d || "");
export function convertToLlm(messages) { return messages; }
export function serializeConversation(messages) {
  return messages.map((m) => {
    const c = typeof m.content === "string" ? m.content : (m.content || []).filter((b) => b.type === "text").map((b) => b.text).join("\\n");
    return "[" + m.role + "]: " + c;
  }).join("\\n\\n");
}
const unsupported = (n) => () => { throw new Error(n + " is not available to extensions in pi-agent-rust"); };
export const createBashTool = unsupported("createBashTool");
export const createReadTool = unsupported("createReadTool");
export const createEditTool = unsupported("createEditTool");
export const createWriteTool = unsupported("createWriteTool");
`;

const MODULES = {
  typebox: TYPEBOX,
  "@sinclair/typebox": TYPEBOX,
  "@earendil-works/pi-ai": PI_AI,
  "@earendil-works/pi-ai/compat": PI_AI,
  "@earendil-works/pi-tui": PI_TUI,
  "@earendil-works/pi-coding-agent": PI_CODING_AGENT,
  "@earendil-works/pi-agent-core": "export {};",
  "@mariozechner/pi-ai": PI_AI,
  "@mariozechner/pi-ai/compat": PI_AI,
  "@mariozechner/pi-tui": PI_TUI,
  "@mariozechner/pi-coding-agent": PI_CODING_AGENT,
  "@mariozechner/pi-agent-core": "export {};",
};

const hooks = `
const MODULES = ${JSON.stringify(MODULES)};
export async function resolve(specifier, context, next) {
  if (Object.prototype.hasOwnProperty.call(MODULES, specifier)) {
    return { url: "pi-virtual:" + specifier, shortCircuit: true };
  }
  return next(specifier, context);
}
export async function load(url, context, next) {
  if (url.startsWith("pi-virtual:")) {
    return { format: "module", source: MODULES[url.slice("pi-virtual:".length)], shortCircuit: true };
  }
  return next(url, context);
}
`;
register("data:text/javascript," + encodeURIComponent(hooks));

// ---------------------------------------------------------------------------
// JSON-RPC
// ---------------------------------------------------------------------------

let nextId = 1;
const pending = new Map();
const send = (msg) => writeOut(JSON.stringify({ jsonrpc: "2.0", ...msg }) + "\n");
const request = (method, params) =>
  new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    send({ id, method, params });
  });
const notify = (method, params) => send({ method, params });

// ---------------------------------------------------------------------------
// ExtensionAPI
// ---------------------------------------------------------------------------

let snapshot = {}; // last context from pi (cwd, model, isIdle, tools, ...)
let initParams = {};
let initialized = false;
const handlers = new Map(); // event type -> [fn]
const tools = new Map();
const commands = new Map();
const flags = new Map();
const controllers = new Map(); // toolCallId -> AbortController
const bus = new EventEmitter();

const toolManifest = () =>
  [...tools.values()].map((t) => ({
    name: t.name,
    label: t.label,
    description: t.description ?? "",
    parameters: t.parameters ?? { type: "object", properties: {} },
    promptSnippet: t.promptSnippet,
  }));
const commandManifest = () => [...commands.entries()].map(([name, c]) => ({ name, description: c.description }));

const warned = new Set();
const unsupported = (name) => () => {
  if (!warned.has(name)) {
    warned.add(name);
    console.error(`[pi-agent-rust] ${name} is not supported for extensions yet (${extensionPath})`);
  }
};

const ui = {
  select: (title, options) => request("pi/ui.select", { title, options }).then((v) => v ?? undefined),
  confirm: (title, message) => request("pi/ui.confirm", { title, message: message ?? "" }),
  input: (title, placeholder) => request("pi/ui.input", { title, placeholder }).then((v) => v ?? undefined),
  notify: (message, level = "info") => void request("pi/notify", { message: String(message), level }),
  setStatus: (key, text) => void request("pi/ui.setStatus", { key, text: text ?? null }),
  setWorkingMessage: unsupported("ctx.ui.setWorkingMessage"),
  setWorkingVisible: unsupported("ctx.ui.setWorkingVisible"),
  setWorkingIndicator: unsupported("ctx.ui.setWorkingIndicator"),
  setHiddenThinkingLabel: unsupported("ctx.ui.setHiddenThinkingLabel"),
  setWidget: unsupported("ctx.ui.setWidget"),
  setFooter: unsupported("ctx.ui.setFooter"),
  setHeader: unsupported("ctx.ui.setHeader"),
  setTitle: unsupported("ctx.ui.setTitle"),
  custom: async () => { unsupported("ctx.ui.custom")(); return undefined; },
  onTerminalInput: () => () => {},
  pasteToEditor: unsupported("ctx.ui.pasteToEditor"),
  setEditorText: unsupported("ctx.ui.setEditorText"),
  getEditorText: () => "",
  editor: async () => undefined,
  addAutocompleteProvider: unsupported("ctx.ui.addAutocompleteProvider"),
  setEditorComponent: unsupported("ctx.ui.setEditorComponent"),
  getEditorComponent: () => undefined,
  getAllThemes: () => [],
  getTheme: () => undefined,
  setTheme: () => ({ success: false, error: "not supported" }),
  getToolsExpanded: () => false,
  setToolsExpanded: () => {},
  theme: new Proxy({}, { get: () => (_c, s) => s }),
};

function makeCtx(signal) {
  return {
    ui,
    get mode() { return snapshot.mode; },
    get hasUI() { return !!snapshot.hasUI; },
    get cwd() { return snapshot.cwd ?? process.cwd(); },
    get model() { return snapshot.model ?? undefined; },
    get thinkingLevel() { return snapshot.thinkingLevel; },
    get scopedModels() { return []; },
    sessionManager: {
      getSessionFile: () => snapshot.sessionFile ?? undefined,
      getSessionId: () => snapshot.sessionId,
      getSessionName: () => snapshot.sessionName ?? undefined,
      getCwd: () => snapshot.cwd,
      getEntries: () => [],
      getBranch: () => [],
    },
    modelRegistry: { find: () => undefined, getAll: () => [], getAvailable: () => [] },
    isIdle: () => snapshot.isIdle !== false,
    isProjectTrusted: () => true,
    signal,
    abort: () => void request("pi/abort", {}),
    hasPendingMessages: () => false,
    shutdown: unsupported("ctx.shutdown"),
    getContextUsage: () => undefined,
    compact: (opts) => void request("pi/compact", { customInstructions: opts?.customInstructions }),
    getSystemPrompt: () => snapshot.systemPrompt ?? "",
    // ExtensionCommandContext
    waitForIdle: async () => {
      while (true) {
        const c = await request("pi/getContext", {});
        if (c.isIdle !== false) return;
        await new Promise((r) => setTimeout(r, 100));
      }
    },
    newSession: unsupported("ctx.newSession"),
    fork: unsupported("ctx.fork"),
    navigateTree: unsupported("ctx.navigateTree"),
    switchSession: unsupported("ctx.switchSession"),
    reload: unsupported("ctx.reload"),
    getSystemPromptOptions: () => ({}),
  };
}

const pi = {
  on(event, handler) {
    if (!handlers.has(event)) {
      handlers.set(event, []);
      if (initialized) notify("pi/subscribe", { events: [event] });
    }
    handlers.get(event).push(handler);
    return () => {
      const list = handlers.get(event) ?? [];
      const i = list.indexOf(handler);
      if (i >= 0) list.splice(i, 1);
    };
  },
  registerTool(tool) {
    tools.set(tool.name, tool);
    if (initialized) notify("pi/toolsChanged", { tools: toolManifest() });
  },
  registerCommand(name, options) {
    commands.set(name, options);
    if (initialized) notify("pi/commandsChanged", { commands: commandManifest() });
  },
  registerFlag(name, options) {
    flags.set(name, options ?? {});
  },
  getFlag(name) {
    const v = (initParams.flags ?? {})[name];
    return v !== undefined ? v : flags.get(name)?.default;
  },
  getCommands: () => [...commandManifest()],
  sendMessage: (message, options) => void request("pi/sendMessage", { message, options: options ?? {} }),
  sendUserMessage: (content, options) => void request("pi/sendUserMessage", { content, deliverAs: options?.deliverAs }),
  appendEntry: (customType, data) => void request("pi/appendEntry", { customType, data }),
  setSessionName: (name) => { snapshot.sessionName = name; void request("pi/setSessionName", { name }); },
  getSessionName: () => snapshot.sessionName ?? undefined,
  setLabel: (entryId, label) => void request("pi/setLabel", { entryId, label: label ?? null }),
  getActiveTools: () => [...(snapshot.activeTools ?? [])],
  getAllTools: () => [...(snapshot.allTools ?? [])],
  setActiveTools: (names) => { snapshot.activeTools = [...names]; void request("pi/setActiveTools", { names }); },
  setModel: (model) => request("pi/setModel", { provider: model.provider, id: model.id }),
  getThinkingLevel: () => snapshot.thinkingLevel,
  setThinkingLevel: (level) => { snapshot.thinkingLevel = level; void request("pi/setThinkingLevel", { level }); },
  getSettings: () => ({}),
  exec(command, args = [], options = {}) {
    return new Promise((resolve) => {
      const child = spawn(command, args, { cwd: options.cwd ?? snapshot.cwd, shell: false, signal: options.signal });
      let stdout = "", stderr = "", killed = false;
      const timer = options.timeout ? setTimeout(() => { killed = true; child.kill(); }, options.timeout) : undefined;
      child.stdout.on("data", (d) => (stdout += d));
      child.stderr.on("data", (d) => (stderr += d));
      child.on("error", (e) => { stderr += String(e); });
      child.on("close", (code) => { if (timer) clearTimeout(timer); resolve({ stdout, stderr, code: code ?? 1, killed }); });
    });
  },
  events: bus,
  registerShortcut: unsupported("pi.registerShortcut"),
  registerMessageRenderer: unsupported("pi.registerMessageRenderer"),
  registerToolRenderer: unsupported("pi.registerToolRenderer"),
  registerEntryRenderer: unsupported("pi.registerEntryRenderer"),
  registerMarkdownTransformer: unsupported("pi.registerMarkdownTransformer"),
  registerProvider: unsupported("pi.registerProvider"),
  unregisterProvider: unsupported("pi.unregisterProvider"),
  registerVirtualModel: unsupported("pi.registerVirtualModel"),
  unregisterVirtualModel: unsupported("pi.unregisterVirtualModel"),
  registerMcpServer: unsupported("pi.registerMcpServer"),
  unregisterMcpServer: unsupported("pi.unregisterMcpServer"),
  getMcpServers: () => [],
  registerPendingNamespace: unsupported("pi.registerPendingNamespace"),
  getPendingNamespaces: () => [],
  appendUsage: unsupported("pi.appendUsage"),
};

// ---------------------------------------------------------------------------
// Event dispatch, with the original runner's chaining rules inside this extension.
// ---------------------------------------------------------------------------

async function runHandler(type, fn, event, ctx) {
  try {
    return await fn(event, ctx);
  } catch (e) {
    notify("pi/error", { event: type, error: e?.stack ?? String(e) });
    return undefined;
  }
}

async function dispatch(event) {
  const type = event.type;
  const list = [...(handlers.get(type) ?? [])];
  const ctx = makeCtx(undefined);
  switch (type) {
    case "input": {
      let changed = false;
      for (const fn of list) {
        const r = await runHandler(type, fn, event, ctx);
        if (r?.action === "handled") return { action: "handled" };
        if (r?.action === "transform") {
          event.text = r.text;
          if (r.images) event.images = r.images;
          changed = true;
        }
      }
      return changed ? { action: "transform", text: event.text, images: event.images } : null;
    }
    case "tool_call": {
      const before = JSON.stringify(event.input);
      for (const fn of list) {
        const r = await runHandler(type, fn, event, ctx);
        if (r?.block) return { block: true, reason: r.reason, terminate: r.terminate, input: event.input };
      }
      return JSON.stringify(event.input) !== before ? { input: event.input } : null;
    }
    case "tool_result": {
      const out = {};
      for (const fn of list) {
        const r = await runHandler(type, fn, event, ctx);
        if (!r) continue;
        for (const k of ["content", "details", "isError"]) {
          if (r[k] !== undefined) { out[k] = r[k]; event[k] = r[k]; }
        }
      }
      return Object.keys(out).length ? out : null;
    }
    case "context": {
      let changed = false;
      for (const fn of list) {
        const r = await runHandler(type, fn, event, ctx);
        if (r?.messages) { event.messages = r.messages; changed = true; }
      }
      return changed ? { messages: event.messages } : null;
    }
    case "before_agent_start": {
      const messages = [];
      let systemPrompt;
      for (const fn of list) {
        const r = await runHandler(type, fn, event, ctx);
        if (r?.message) messages.push(r.message);
        if (typeof r?.systemPrompt === "string") { systemPrompt = r.systemPrompt; event.systemPrompt = r.systemPrompt; }
      }
      return messages.length || systemPrompt !== undefined ? { messages, systemPrompt } : null;
    }
    default: {
      let last = null;
      for (const fn of list) {
        const r = await runHandler(type, fn, event, ctx);
        if (r !== undefined) last = r;
      }
      return last;
    }
  }
}

async function handle(method, params) {
  if (params?.context) snapshot = params.context;
  switch (method) {
    case "initialize": {
      initParams = params ?? {};
      snapshot = { cwd: params?.cwd, hasUI: params?.hasUI, mode: params?.mode, flags: params?.flags };
      const mod = await import(pathToFileURL(extensionPath).href);
      const factory = mod.default ?? mod;
      if (typeof factory !== "function") throw new Error("Extension has no default export function");
      await factory(pi);
      initialized = true;
      return {
        tools: toolManifest(),
        commands: commandManifest(),
        flags: [...flags.entries()].map(([name, f]) => ({ name, description: f.description, type: f.type, default: f.default })),
        events: [...handlers.keys()],
      };
    }
    case "event":
      return (await dispatch(params.event)) ?? null;
    case "tool/execute": {
      const tool = tools.get(params.name);
      if (!tool) throw new Error(`Tool ${params.name} not found in ${extensionPath}`);
      const controller = new AbortController();
      controllers.set(params.toolCallId, controller);
      try {
        const onUpdate = (partial) => notify("pi/toolUpdate", { toolCallId: params.toolCallId, partial });
        const r = await tool.execute(params.toolCallId, params.args ?? {}, controller.signal, onUpdate, makeCtx(controller.signal));
        return { content: r?.content ?? [], details: r?.details ?? null, isError: !!r?.isError, terminate: !!r?.terminate };
      } finally {
        controllers.delete(params.toolCallId);
      }
    }
    case "command/execute": {
      const cmd = commands.get(params.name);
      if (!cmd) throw new Error(`Command ${params.name} not found`);
      await cmd.handler(params.args ?? "", makeCtx(undefined));
      return null;
    }
    case "shutdown":
      setTimeout(() => process.exit(0), 10);
      return null;
    default:
      throw new Error(`Unknown method ${method}`);
  }
}

const rl = createInterface({ input: process.stdin });
rl.on("line", (line) => {
  let msg;
  try {
    msg = JSON.parse(line);
  } catch {
    return;
  }
  if (msg.method && msg.id !== undefined) {
    handle(msg.method, msg.params).then(
      (result) => send({ id: msg.id, result: result ?? null }),
      (e) => send({ id: msg.id, error: { code: -32000, message: e?.message ?? String(e) } }),
    );
  } else if (msg.method) {
    if (msg.method === "tool/cancel") controllers.get(msg.params?.toolCallId)?.abort();
  } else if (msg.id !== undefined) {
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    if (msg.error) p.reject(new Error(msg.error.message));
    else p.resolve(msg.result);
  }
});
rl.on("close", () => process.exit(0));
void randomUUID;
