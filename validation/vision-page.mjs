// Writes vision.html, the Vision Inference Estimator, from index.html.
//
// The two pages are the same file but for two lines: which sizer the page is (PAGE_SIZER) and its <title>.
// Each stays one self-contained file that opens straight from disk, and the engine exists once, in index.html.
// Run this after every change to index.html.
//
// Usage: node validation/vision-page.mjs           writes vision.html
//        node validation/vision-page.mjs --check   exits 1 if vision.html is missing or out of date
import { readFileSync, writeFileSync, existsSync } from "node:fs";

const INDEX = new URL("../index.html", import.meta.url), VISION = new URL("../vision.html", import.meta.url);
const SWAPS = [
  ['const PAGE_SIZER = "llm";', 'const PAGE_SIZER = "vis";'],
  ["<title>HPE LLM Inference Estimator</title>", "<title>HPE Vision Inference Estimator</title>"],
];

let html = readFileSync(INDEX, "utf8");
for(const [from, to] of SWAPS){
  if(html.split(from).length !== 2) throw new Error(`index.html layout changed: expected exactly one "${from}"`);
  html = html.replace(from, to);
}

if(process.argv.includes("--check")){
  const ok = existsSync(VISION) && readFileSync(VISION, "utf8") === html;
  console.log(ok ? "vision.html is up to date." : "vision.html is missing or out of date: run node validation/vision-page.mjs");
  process.exit(ok ? 0 : 1);
}
writeFileSync(VISION, html);
console.log(`Wrote vision.html (${Math.round(html.length/1024)} KB).`);
