import { cp, mkdir, copyFile } from "node:fs/promises";

await mkdir("dist", { recursive: true });
await copyFile("app/templates/index.html", "dist/index.html");
await cp("static", "dist/static", { recursive: true });
