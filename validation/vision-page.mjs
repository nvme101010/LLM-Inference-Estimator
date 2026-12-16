// Writes vision.html (the Vision Inference Estimator) and agents.html (the Agent Inference Estimator) from index.html.
//
// Each page is the same file as index.html but for two lines: which sizer the page is (PAGE_SIZER) and its <title>.
// Each stays one self-contained file that opens straight from disk, and the engine exists once, in index.html.
// Run this after every change to index.html.
//
// Usage: node validation/vision-page.mjs           writes vision.html and agents.html
//        node validation/vision-page.mjs --check   exits 1 if either is missing or out of date
import { readFileSync, writeFileSync, existsSync } from "node:fs";

const INDEX = new URL("../index.html", import.meta.url);
const PAGES = [
  {file: "vision.html", sizer: "vis", title: "HPE Vision Inference Estimator"},
  {file: "agents.html", sizer: "agt", title: "HPE Agent Inference Estimator"},
];
const index = readFileSync(INDEX, "utf8");
const pageOf = ({sizer, title}) => {
  let html = index;
  for(const [from, to] of [['const PAGE_SIZER = "llm";', `const PAGE_SIZER = "${sizer}";`],
                           ["<title>HPE LLM Inference Estimator</title>", `<title>${title}</title>`]]){
    if(html.split(from).length !== 2) throw new Error(`index.html layout changed: expected exactly one "${from}"`);
    html = html.replace(from, to);
  }
  return html;
};

const check = process.argv.includes("--check");
let stale = 0;
for(const page of PAGES){
  const url = new URL(`../${page.file}`, import.meta.url), html = pageOf(page);
  if(check){
    const ok = existsSync(url) && readFileSync(url, "utf8") === html;
    console.log(ok ? `${page.file} is up to date.` : `${page.file} is missing or out of date: run node validation/vision-page.mjs`);
    if(!ok) stale++;
  } else {
    writeFileSync(url, html);
    console.log(`Wrote ${page.file} (${Math.round(html.length/1024)} KB).`);
  }
}
process.exit(stale ? 1 : 0);
