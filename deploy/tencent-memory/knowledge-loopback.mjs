// Launch the pinned MemoryKnowledge app without its unprotected HTTP listener.
import { createHash, timingSafeEqual } from "node:crypto";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const root = process.env.AGATA_TENCENT_CHECKOUT;
const key = process.env.KNOWLEDGE_SERVICE_KEY;
if (!root || !key || key.length < 32) {
  throw new Error("AGATA_TENCENT_CHECKOUT and a dedicated KNOWLEDGE_SERVICE_KEY of at least 32 characters are required");
}
const moduleDir = resolve(root, "MemoryKnowledge");
const requireKnowledge = createRequire(resolve(moduleDir, "package.json"));
const { serve } = requireKnowledge("@hono/node-server");
const { createApp } = await import(pathToFileURL(resolve(moduleDir, "src/server.ts")).href);
const { app, config, knowledgeTelemetry } = createApp();
await knowledgeTelemetry.initialize();
const hash = (text) => createHash("sha256").update(text).digest();
const expected = hash("Bearer " + key);
const server = serve({
  hostname: "127.0.0.1",
  port: config.port,
  fetch(request) {
    if (!timingSafeEqual(hash(request.headers.get("Authorization") ?? ""), expected)) {
      return new Response("Authentication required", { status: 401 });
    }
    return app.fetch(request);
  },
});
for (const signal of ["SIGINT", "SIGTERM"]) {
  process.once(signal, async () => {
    await knowledgeTelemetry.shutdown();
    server.close(() => process.exit(0));
  });
}
