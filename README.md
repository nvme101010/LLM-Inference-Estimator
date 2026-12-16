# HPE LLM Inference Estimator

Sizing estimate: the HPE servers and GPUs your models and users need, on as few servers as do the job, with each copy of a model running within one server. Does not cover one copy of a model spread over several servers, or NVL rack-scale systems.

A single-page tool for estimating what LLM inference needs. Pick a model, the number of concurrent users, a workload and a speed goal, and it recommends the deployment estimated to meet the goal on the fewest servers, then with the least GPU memory in total. Add up to four models and it sizes them together on one kind of board:

- **Memory:** model weights, KV cache, activations and overhead, per GPU and in total, in GB or GiB.
- **Speed:** estimated tokens per second per user and time to first reply while new prompts keep arriving, each with a likely range measured against published benchmarks, including thinking time for models that reason before answering.
- **Capacity:** how many GPUs and servers of each board it takes, and how many users they can handle: what fits in memory, and what also reaches the speed goal on the estimate.
- **Server (optional, beta):** the CPUs, system memory and local storage around those GPUs, following NVIDIA's recommendations for certified inference servers.

- **Images and video:** on their own page, `vision.html` (the Vision Inference Estimator), on models that take them, the images sent with each request, or live video streams read a window at a time, sized as the prompt tokens the model's own processor turns them into, plus the vision encoder's pass.

It covers 40+ popular open models (Qwen, Gemma, Llama, DeepSeek, gpt-oss, GLM, Kimi, Mistral and others) on NVIDIA L4, H200 NVL, HGX H200, HGX B200, HGX B300, RTX PRO 4500/6000 Blackwell, and AMD MI350P and MI355X.

## Agents

`agents.html` is the Agent Inference Estimator, for agents that work through a task in steps. Each step is one request: the whole context so far goes in, a tool call comes out, the tool runs, and its result is added for the next step.

It asks for the **agent runs at once** (sub-agents count as runs), the **starting context**, the **steps per run**, what each step **reads** from its tool and **writes**, the **tool time per step**, the context a run is **compacted at** (blank for the model's limit) and the minutes **a run** is given. From those:

- **A run's context grows** from its start by what each step reads and writes. A step's prompt is taken at the run's average context, of which only the tool's result is new; the rest is cached. With prompt caching off, every step reads its whole context again.
- **Memory holds every run in progress.** They are at different points, so each is counted at the average plus two standard errors of the mean for the runs on a copy, and never above the longest: one run alone is counted at its longest, many at close to the average.
- **A run waiting on its tool holds memory but takes no part in the engine's steps**, so the batch is the share of runs in the model at once.
- **Compaction:** at the limit the model writes a summary, taken as 4,000 tokens, and the run carries on from its start plus that.
- **The goal is the time a whole run takes**, tools included, judged at the cautious end of the estimate. The page adds **Time per run** and **Runs an hour**.

Each of these is asked as a question a customer can answer (how long is a task, what do its tools hand back, how fast are its tools, how soon must a task finish, when is its history trimmed), with a list of typical cases and the figure each stands for; **Enter a number** in any list takes a measured one. The cases and the three presets (coding, research, support or ops) are round figures of the page's own, not measurements.

Measured figures come from traces of a few typical tasks (LangSmith, Langfuse, OpenTelemetry, or the agent framework's logs): steps are the model calls in one task; what a step reads is the growth in input tokens from one call to the next, less what the model wrote; tool time is the gap between one call ending and the next starting; runs at once are the users at the busiest moment times the agents each starts, sub-agents included. Not modeled: KV cache moved off the GPUs while a tool runs, and agents that call several models. One agent workload per model. Links carry the runs as `an` (steps), `aa` (read per step), `at` (tool seconds), `al` (compact at) and `am` (minutes), with `sz=agt`.

## Sizing profiles

**Size for** sets how much spare capacity the recommendation carries, on both pages.

- **Minimum** (the default): the least GPU memory that meets the goal for the users entered, with nothing spare.
- **Recommended**: the copies of the model are counted for more users than entered: **Headroom** in Advanced settings, 30% unless changed, rounded up to a whole user. The speeds shown are at the users entered, and the headroom shows as room left.
- **Enterprise HA**: the same load, plus one server of the same build more than it takes (N+1), within **Nodes**. A copy never spans servers, so with any one server down the rest still carry the sized load within the goal. Speeds are shown with every server up. When Nodes leaves no room for the spare server, the page says so.

Not covered: a failed GPU inside a server takes down the copy using it; power, network, storage and a second site are not sized; the headroom is one figure, not a model of bursts, and it stacks with the peak multiplier in Estimate from daily traffic. With several models each takes the headroom and no spare server is added, since the models share servers. Links carry the profile (`pf`) and the headroom (`hd`).

## Nodes

Each server (node) holds up to 8 GPUs. When one server of a board can't serve every user, the model runs on more servers of the same build, up to **Nodes** in Advanced settings (URL key `nd`; 8 by default, and 1 sizes a single node as before 1.13.0): every server but the last full, the last at the smallest size the board comes in. Each server runs whole copies of the model, as several models' copies already share servers. A copy never spans servers, so each runs as fast as on one server and the speed figures need nothing new; the servers need only the network that brings requests in, with a load balancer spreading users over the copies. A second server is taken only when one can't do the job, then a third, and so on: the suggestion is the board that does it on the fewest servers, then with the least GPU memory, so every answer one server gives is unchanged. Llama 3.1 405B for 128 chat users at the default goal takes 2 × HGX B200, where one served 87 of them. If the most servers Nodes allows can't serve every user, the row says how many they do serve.

For production, plan at least one more node (or replica) than this, so the service keeps running if one fails or is being updated. **Enterprise HA**, under Size for, sizes that server (see Sizing profiles).

GPU counts round up to what can be bought. H200 NVL servers take 1, 2, 4 or 8 cards, but an NVLink bridge joins at most 4 of them, so one copy of a model spans at most 4 and 8 cards run two copies. **Pipeline across bridge groups** in Advanced settings (off by default) lets one copy span both groups as two pipeline stages, tensor-parallel within each and handing activations between them over PCIe (vLLM's `--tensor-parallel-size 4 --pipeline-parallel-size 2`): that fits a model or a KV cache that one group can't hold, at about one group's speed per user, since each stage still reads all of its weights for every token; two copies of 4 are still preferred when they fit. Pipelined figures are modeled, not yet fitted to a benchmark. The HGX H200, HGX B200 and HGX B300 are sold only as 8-GPU systems, with all 8 GPUs joined through NVSwitch. So is the AMD MI355X, but with no switch: each GPU has one Infinity Fabric link to each of the other 7, so a copy split across 2 or 4 of them uses only the links among them and pays more per layer than on an HGX. RTX PRO 4500 servers hold up to 5 cards (the limit on HPE servers).

A copy is split only where the engine can split it: vLLM divides a layer's attention heads evenly over the tensor-parallel GPUs, so the query heads must divide by the split, and the KV heads must too (or the split by them). Phi-4's 10 KV heads run on 1 or 2 GPUs, and Qwen2.5 7B (28 heads) and GLM-4.7 Flash (20) on up to 4.

### Servers view

The answer opens by server. **Servers in scope** picks the HPE servers to consider (all by default; the customer's standard builds, say). The page sizes the model on every configuration of those servers — each server with each GPU it takes, at the count and wiring HPE supports — and shows:

- **the recommendation**: the configuration the GPU view would suggest — not split over PCIe, then the fewest servers, the least GPU memory, not pipelined, fewer GPUs per copy, faster — then the most room and the fewest rack units, with its build (chassis, GPUs, bridges, CPUs, memory, storage, power), figures and how the model is laid out on the cards;
- **room to grow**: on the recommendation, what the same server serves with its open bays filled;
- **every server in scope**: the configurations that hold the model, with the smallest server that also works tagged *Smaller server* and bigger ones with more room tagged *More room*; for the rest, the most GPU memory they carry against what the model needs;
- **one configuration in detail**, folded away under its name until opened with the arrow: how its cards are wired, every layout the wiring allows (TP within an NVLink group or NVSwitch; TP within groups × PP across them, when Pipeline across bridge groups is on; on PCIe cards, TP over PCIe or PP over PCIe) at each number of copies, and its build.

GPUs per copy, when fixed in Advanced settings, and Pipeline across bridge groups limit the layouts here as they do in the GPU view.

**Several models** are sized together, as the GPU view does: each model runs as copies of its own, the copies are packed into servers of one kind with one kind of GPU, and spare GPUs run extra copies of the models furthest from their goals. A copy of each model must fit on one server. The recommendation follows the GPU view's order, plus one rule it never needs: on the same GPU, fewer servers win even with more cards. The card gives each server's build and every model's figures and layout; the configuration detail is for one model only.

Pipelined layouts are modeled, not yet fitted to a benchmark, and say so. The server catalog is the JSON block `id="catalog-hpe"` in `index.html`; edit it when HPE revises its QuickSpecs. URL keys: `vw=gpu` opens the GPU view, `hs` lists the servers in scope (dot-separated ids), `cf` the configuration in detail, `mm` the System memory setting.

### HPE servers

In the GPU view each board is sized as in one HPE server that takes it, at that server's limits, and says so: the server the Servers view recommends for that board whenever the figures are the same there, else the first server that sells it; the Servers view compares every server, and **Servers in scope** narrows it (URL key `hs`). The list is every current HPE ProLiant and HPE Compute XD server that takes one of these GPUs:

| HPE server (US QuickSpecs version) | Boards (most cards per server) | Notes |
|---|---|---|
| ProLiant Compute DL380a Gen12 · 4U · 2 × Xeon 6 (v20) | L4, RTX PRO 6000 (8), H200 NVL | H200 NVL in two 4-way NVLink groups (S4A91C, supported only here, and not in the 10-card layout). Holds up to 10 double-wide / 16 single-wide; a node is sized at 8 |
| ProLiant Compute DL380 Gen12 · 2U · 2 × Xeon 6 (v20) | L4 (8), RTX PRO 4500 (5), RTX PRO 6000 (3), H200 NVL (2) | H200 NVL and RTX PRO 6000 power-capped at 450 W, 27 °C; NVLink bridges not supported, so a split copy runs over PCIe |
| ProLiant DL385 Gen11 · 2U · 2 × EPYC 9004/9005 (v49) | L4 (8), RTX PRO 4500 (4), RTX PRO 6000 (4), H200 NVL (4), MI350P (4) | H200 NVL with the 2-way S4A90C bridge only: a copy spans 2, or 4 as TP 2 × 2 stages. MI350P needs 450 W power capping; HPE targets shipping from December 2026 |
| ProLiant Compute DL345 Gen12 · 2U · 1 × EPYC 9005 (v13) | L4 (6), RTX PRO 4500 (4), RTX PRO 6000 (2) | L4: 6 in the rear of the standard chassis, 4 in the front of the GPU chassis |
| ProLiant Compute DL340 Gen12 · 2U · 1 × Xeon 6 (v16) | L4 (4) | front GPU chassis; the 4x kit needs a Rich I/O 6xx1P |
| ProLiant Compute ML350 Gen12 · 4U tower · 2 × Xeon 6 (v18) | L4 (4), RTX PRO 4500 (4) | external GPU fan kit for 30 °C |
| ProLiant ML110 Gen11 · tower · 1 × Xeon (v36) | L4 (2) | CPU limited to 150 W; 25 °C |
| ProLiant Compute DL320 Gen12 · 1U · 1 × Xeon 6 (v21) | L4 (4) | GPU server needs a Rich I/O 6xx1P; above 270 W, the closed-loop liquid cooling fan kit |
| ProLiant Compute DL325 Gen12 · 1U · 1 × EPYC 9005 (v13) | L4 (4) | front of the GPU server |
| ProLiant Compute DL360 Gen12 · 1U · 2 × Xeon 6 (v20) | L4 (3) | low-profile, rear slots |
| ProLiant DL365 Gen11 · 1U · 2 × EPYC 9004/9005 (v46) | L4 (2), RTX PRO 4500 (2) | GPU CTO model |
| ProLiant DL145 Gen11 · 2U edge · 1 × EPYC 8004 (v23) | L4 (3), RTX PRO 4500 (1) | |
| ProLiant Compute XD685 · 5U DLC / 6U air · 2 × EPYC 9005 (v16) | HGX H200, HGX B200, HGX B300, MI355X | whole 8-GPU systems; H200 air-cooled in 6U or liquid in 5U; B200, B300 and MI355X liquid-cooled only, in 5U |
| Compute XD690 · 10U air · 2 × Xeon 6 (v6) | HGX B300 | whole 8-GPU system, air-cooled: the B300 without facility water; about 500 lb |
| ProLiant DL585a Gen13 · 10U · 2 × EPYC 9006 (v1) | RTX PRO 6000 (8) | 1, 2, 4 or 8 cards, on a PCIe Gen6 switchboard shared by both CPUs; two processors only |
| ProLiant DL525 Gen13 · 1U · 1 × EPYC 9006 (v1) | L4 (3), RTX PRO 4500 (4), RTX PRO 6000 (2) | RTX PRO cards in the front slots of the Front FHFL PCIe CTO server; L4 in the rear, two of the three slots x8 |

On **Auto** each board sits in the first server above that lists it. That matches the board's own figures, except the MI350P, which is now sized at the DL385 Gen11's 4 cards. Gen11 servers with a Gen12 successor that takes the same GPUs are left out. HPE also lists the RTX PRO 4500 and 6000 for the EL2000 EL240 Gen12 and Edge Server e930t without a card count, so those are named beside the picker but not sized. Storage, Superdome, Compute Scale-up and EL8000 systems are out of scope.

**Cooling** is set per configuration, since the GPU decides it on some servers. Every PCIe server here is air-cooled. The XD685 runs the HGX H200 air-cooled in 6U or with direct liquid cooling in 5U, and the HGX B200, B300 and MI355X only with direct liquid cooling, in 5U; the XD690 runs the HGX B300 air-cooled in 10U. Where both exist, the page sizes and counts the air-cooled build, which needs no facility water. Each build has a **Cooling** row, flagged when the configuration is liquid-cooled only (it needs facility water and a coolant distribution unit), naming any server that runs the same GPUs air-cooled; the server tables show each configuration's chassis and cooling, and rack units, and so the tie-break on the fewest, follow the configuration (`cooling` in the catalog).

**Sources, all US:** HPE's *NVIDIA Accelerators for HPE* QuickSpecs (version 83, 8 September 2026) for which servers take which GPU and bridge (the XD690 and the Gen13 servers, which it doesn't list, from their own QuickSpecs), and each server's US QuickSpecs (version in the table; link, version and date in the catalog's `quickspecs` field) for card counts and constraints. The sizer is for the US; confirm a build against the current US QuickSpecs.

Separately, one copy of a model is split across 1, 2, 4 or 8 GPUs. Serving engines need the split to divide the model's attention heads evenly, so this is a software rule that applies to every board. On a 5-card RTX PRO 4500 server, one copy uses at most 4 cards and the fifth can run another copy. When the GPUs bought are more than one copy needs, as with a small model on an 8-GPU HGX system, they run more copies rather than one copy split wider, unless only the wider split reaches the speed goal: copies leave room for far more users, and it is how small models are served in production.

**Speed under load:** each concurrent user is taken to send a new request as soon as the last is answered, so new prompts keep arriving while replies stream. Reading them takes a share of the engine's time, in steps shared with everyone's next token, so speed per user is the average over prompt reads and the time between them, and the first token includes the average wait for other users' prompts queued ahead (each user has one request at a time, so a single user never waits). **Output, all users** is the replies finished each second times their length, which is less than users × speed per user, since each request streams only after its wait and its prompt read. Speed on this setup shows the request rate, how busy reading prompts keeps the engine, and the speed between prompt reads. Long new prompts (RAG, long documents) cost the most; chat barely notices.

**Prompt caching** is modelled the way vLLM and SGLang run by default: the repeated part of each prompt (a shared system prompt, earlier turns) is reused, so only the new part is read before the first reply, and the shared part is stored once per GPU. That presumes a warm cache, so every recommendation says so, with how much of each prompt it reads (512 of each 2,048-token Chat prompt, by default). Prompts not yet in the cache take longer: turn caching off in Advanced settings to size for them. With 16 Chat users on Llama 3.1 8B, that changes the suggestion from an RTX PRO 4500 to an L40S.

**Several workloads:** one model often serves more than one kind of request at once, such as 16 chat users alongside 10 RAG users. **Add another workload** gives each its own number of concurrent users and its own prompt and reply lengths, up to four in all. They share the same copies of the model: memory adds up across them, and because one decode step serves the whole batch, every user streams at the same speed. Each workload has its own first-token time: the headline shows the slowest, and the speed goal is checked against it. Every workload's prompts join one queue, so each first token is the same average wait for prompts ahead plus the time to read that workload's own prompt. Workloads that need a different model are a second model (below).

**Several models:** **Add another model** sizes up to four models together, each with its own users, workloads, precision and speed goal. Tabs above the controls switch between them; overhead, prompt caching and Server apply to all. Each model runs as copies of its own on GPUs of its own, sized as it would be alone but before rounding up to a server size. The copies of every model are then packed into servers of one kind of board, the widest first, so every server but the last is full; a server that isn't full shrinks to the smallest size the board comes in, and its spare GPUs run extra copies of the models closest to their goals. Each model then uses the fewest GPUs per copy that still meet its goal; on its own, each is sized on no more servers than Nodes allows. The suggestion is the board where every model meets its goal with the least GPU memory in all. A Models panel shows how each model runs and the GPUs of every server; with Server set to NVIDIA guidance, each server is sized for the models on it, its storage holding each one's weights once.

**Thinking models:** the Thinking switch under Reply length sets how many tokens a model thinks before answering. **Users see the thinking** says which wait the speed goal is judged on. On (the default), the UI streams the thinking, so it's the first token. Off, users wait for the answer, so the tile becomes **Answer starts** and the goal's limit applies to that: within 15 s for Fast, 30 s for Smooth chat and 60 s for Readable, limits of the estimator's own, since a first reply in 1 to 5 s is out of reach once thousands of thinking tokens come first.

**Three pages.** `agents.html` is the Agent Inference Estimator, for multi-step agents (see Agents). `index.html` is the LLM Inference Estimator, for text (chat, RAG, single agent steps, summaries). `vision.html` is the Vision Inference Estimator, for images and video: it lists only the models that take images, offers the Image understanding, Read documents and Watch cameras workloads, and starts on Nemotron 3.5 Super VL watching video streams. The text page never counts images or video. Each page links to the other, and a link opened on the wrong page (a vision link on `index.html`, or a text link on `vision.html`) moves to the right one with its settings; vision links carry `sz=vis`.

`vision.html` and `agents.html` are each `index.html` with two lines changed (which sizer it is, and its title), so all three stay self-contained and the engine exists once. After any change to `index.html`, run `node validation/vision-page.mjs` to rewrite it; `--check` fails if it is out of date, and the Container workflow runs that check.

**Images (vision-language models):** 27 of the models take images, and say so under the model picker: the Qwen3.5, 3.6 and 3.8 models, Qwen3-VL and Qwen2.5-VL, Gemma 3 and 4, Llama 4 Scout, Muse Spark Open, the current Mistral models, Nemotron 3.5 Super VL and Bolt, DeepSeek V4.1 Flash, GLM-5.3 Flash, Kimi K3 and MiniMax-M3 and M3.1 Flash. On those, **Images per request** appears under Reply length, and once there is an image, **Each image is a** asks what it is, and the **Image understanding** workload starts at one image with 1K of text. Each added workload has its own image count.

A model turns an image into prompt tokens: the vision encoder cuts it into patches and hands the language model one token per patch or small group of patches. Those tokens fill context and KV cache like text and are read before the first reply, so the page sizes a workload's images as that many more prompt tokens, new on every request (earlier turns' images are cached like the rest of the conversation), and adds the encoder's own pass over each image to the first token. How many tokens an image becomes follows each model's processor (`VIS` in `index.html`), read from its preprocessor config and processor code on Hugging Face in December 2026:

| Models | Rule | Full HD screenshot (1920 × 1080) |
|---|---|---|
| Qwen3.5 / 3.6 / 3.8, Qwen3-VL | one token per 32 × 32 px, 64 to 16,384 | 2,042 |
| Qwen2.5-VL, GLM-5.3 Flash, Kimi K3, Muse Spark Open | one token per 28 × 28 px, up to 16,384 (GLM 8,000, Muse Spark 4,096) | about 2,693 |
| Mistral Small 4, Medium 3.5, Devstral Small 2, Ministral 3 | one token per 28 × 28 px plus one per row, images over 1,540 px scaled down | 1,736 |
| Nemotron 3.5 Super VL, Bolt | one token per 32 × 32 px, 256 to 3,328, images over 2,048 px scaled down | 2,042 |
| Llama 4 Scout | 336 px tiles of 144 tokens, 16 at most, plus one of the whole image | 1,887 |
| DeepSeek V4.1 Flash | one token per 42 × 42 px plus one per row, 1,024 at most | 991 |
| MiniMax-M3, M3.1 Flash | one token per 28 × 28 px, scaled down to 672 px: 576 at most | 560 |
| Gemma 4 | a token budget, 280 by default (70 to 1,120 can be set), whatever the image's size (its shape moves it by a few) | 266 |
| Gemma 3 | every image resized to 896 px: 256 tokens | 258 |

Image size is picked by what the image is, each a common resolution counted at its real width and height: a small photo or chart (640 × 480), a photo or slide (HD, 1280 × 720), a screenshot (Full HD, 1920 × 1080, the default), a scanned page (A4 at 150 dpi, 1240 × 1754), fine detail (4K) or a full-size phone photo (12 MP). There is no one recommended size: bigger images cost more tokens and time, so pick the smallest that still shows what the model must read. Text in screenshots and scans needs their full resolution; a general photo rarely needs more than HD, and many models scale large images down anyway (the table's limits). The image count is trimmed to what the model's context holds beside 512 tokens of text. Where a card or config was gated or silent, the rule comes from the nearest primary source and the model's note says so: Muse Spark Open and GLM-5.3 Flash from NVIDIA NeMo's port of their processors, Mistral Medium 3.5's row separators assumed as on the other Mistral models, and vision encoder sizes worked out from their layers and widths where no card gives one. The encoder's time is its FLOPs (2 × parameters × patches) at the share of one GPU's compute that prompt reading reaches: modeled, since no benchmark in the validation set sends images. Not sized: audio input, the CPU work of decoding and resizing images (budget cores for it at high request rates), and a custom model's images (add their tokens to its prompt length). A request with no images is sized exactly as before.

**Documents:** a model never reads a file; software in front of it turns each page into an image, into text, or into both. The **Read documents** workload asks in those terms, under a **Reading documents** panel: **Pages per document**, **Pages are read** (As images, As text, As both) and **Page quality** (a letter page rendered at 100, 150 or 200 dots an inch). A page read as an image costs what an image of that size does on the model; one read as text is taken as 700 tokens, a full page of print (an assumption). A line under the inputs gives the tokens a page and a document come to, says when the model scales a page down to fit its limit on an image, and when a document outgrows the context and is split into several requests. Concurrent users becomes Documents at once, and a **Pages a minute** tile gives what the setup reads at that number. Parsing, rendering and OCR run on CPUs and are not sized. Link keys: `dp`, `dm`, `dq`.

**Video streams:** 19 of those models also read video (all but Gemma 3, Llama 4 Scout, the Mistral models, DeepSeek V4.1 Flash and Kimi K3, whose released processor takes images only). The **Watch cameras** workload sizes cameras (or screen feeds) watched for events, each one a live stream. A model never sees a stream: the serving side cuts it into windows, and every so many seconds each stream sends the last window of video, sampled at a frame rate, with a question, for a short reply (by default 10 s of video every 10 s at 2 frames a second and 480p, 512 tokens of text in and 128 out). A **Watching cameras** panel opens under the inputs and asks what someone running cameras knows: **Check every** (seconds between answers: how soon you must know of an event), **Look back** (seconds of video each answer looks at: the longest event to catch) and **Detail** (how small or fast the thing to spot is. Low: 1 frame a second at 360p; Medium: 2 at 480p; High: 4 at 720p; Custom shows the frame rate and the video resolution, 240p to 1080p). A line under it says what each check sends and how many tokens the model reads it as, and Concurrent users becomes Cameras watched. The **Room for** tile gives the most cameras the setup watches within the goal, and what that comes to a GPU. Changing these keeps the workload Watch cameras. The answer gains a **Keeps up** tile beside speed and first token: Yes, Barely (only on the central estimate) or No, with how long an answer takes against the time to the next window.

- **Tokens.** Frames go through the vision encoder like images, and most models merge every 2 frames into one group of tokens: one token per 32 × 32 px of the frame on the Qwen models (413 a group at 480p, with its timestamp and markers), per 28 × 28 px on Qwen2.5-VL, GLM-5.3 Flash and MiniMax (768 a group at most), 256 a group on Nemotron 3.5 (its optional pruning is not counted), 144 at most on Muse Spark Open, and 70 a frame on Gemma 4, unmerged. A window is trimmed to what the model takes in one request at its default settings: 24,576 video tokens on Qwen, 32 frames on Gemma 4, 4,096 tokens on Muse Spark Open, and the context.
- **No prompt cache for the video.** A window that slides drops its oldest frames, which breaks the cached start of the prompt, so every window's tokens are read in full; a window longer than its stride is read again each time. Only the text before the video (the shared system prompt) is cached.
- **Load.** A user sends the next request on getting a reply; a stream sends its next window when its stride is up. So a stream workload's requests arrive at streams ÷ seconds between windows, or as fast as they are answered if that is slower (the stream has fallen behind).
- **The goal, in a stream's terms.** When every workload on the model is a video stream, the Speed goal reads **Answer starts within 5 s / 2 s / 1 s**: the first reply to each check comes within that time. The chat goals' floor on tokens a second (10, 20 or 40) is dropped, since it is how fast a person reads a chat reply; a stream's short answers are bounded by keeping up instead. With a chat or other workload on the same model, the goal and its floor are as for chat, since every request shares one speed.
- **Keeping up.** With a goal set, a stream workload meets it only if each window is answered before the next arrives, at the cautious end of the estimate: first token at its slow end plus the reply at the low end of speed, within the stride. The Keeps up tile says so, and Show the math has the row and the share of streams with a window in flight. With Any speed, nothing checks it.
- **Decoding the feeds.** A feed is decoded before any frame is sampled from it, and with H.264 or HEVC that is every frame the camera sends: streams × 30 frames a second at the resolution picked under Cameras send (720p to 4K, 1080p by default). The Video decode tile says where it runs, and the server is sized for it. On the GPUs: their hardware decoders (NVDEC) where NVIDIA lists them (4 on L4, 7 on H200 and B200), at NVIDIA's indicative 1080p rate per decoder (771 frames a second on H200, 903 on L4, 1,872 on B200), planned to 70% of it. On the CPUs: software decode at an assumed 240 frames a second of 1080p per core (the page's own assumption, not a benchmark), and those cores are added to the server's CPUs in steps of 8 (the CPU cores tile and the bill of materials say how many). Where that would take a server past 256 cores, or on a whole 8-GPU system whose CPUs aren't sized here, the tile asks for an ingest server of about the cores needed. RTX PRO, B300 and AMD boards aren't in NVIDIA's list, so no hardware decoders are counted for them. Decoding on the GPUs needs a serving stack that uses NVDEC (NVIDIA Dynamo does; plain vLLM decodes on the CPU), and the decoded frames' GPU memory isn't counted. Sources: [Dynamo video decode GPU requirements](https://docs.nvidia.com/dynamo/dev/multimodal/video-decode-gpu-requirements.md), [NVDEC Application Note](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/nvdec-application-note/index.html).
- **Thinking.** Thinking tokens are written before every answer, so a few thousand of them take longer than the stride on any hardware. Picking Watch cameras therefore turns Thinking off where the model allows it (leaving the preset puts it back at the model's default; a link keeps what it says). If it is on, the panel says how many tokens it adds and the advice names it first.
- **Cautious on memory and speed.** KV cache and the decode batch are sized as if every stream had a window in flight at once. That is the worst case (windows landing together); when windows are answered early, real use is lower.

Frames are counted at the video resolution's width and height. Not sized: decoding the video (CPU cores or the GPU's hardware decoder, per stream), audio tracks, and video on a custom model. The video figures rest on each model's video processor config, read in December 2026, and like images are modeled: no benchmark in the validation set sends video. An added workload can be Watch cameras at the preset's window and frame rate; the panel sets the first workload's. A link carries the settings as `vr` (frames a second), `vn` (look back), `vs` (check every) and `vp` (video resolution); `ip` is the image resolution.

**RAG pipelines:** the estimate covers the LLM only. RAG also needs an embedding model and usually a reranker, which aren't sized. Small ones (under ~1B parameters) add a few GB and can share a GPU or run on CPU at low traffic; a 4–8B reranker, or heavy traffic, needs its own GPU.

Not sure how many concurrent users to plan for? **Estimate from daily traffic** turns people, requests per day and hours of use into a concurrent-user count.

## Server, by NVIDIA's guidance (beta)

This part is in beta: its rules and figures are still being worked on and may change.

Set **Server** to **NVIDIA guidance** in Advanced settings to size the whole server, following the inference server table in NVIDIA's [Certified Systems Configuration Guide](https://docs.nvidia.com/certification-programs/latest/nvidia-certified-configuration-guide.html). GPU counts then round up to 2, 4 or 8 per server, split evenly across two CPU sockets (2 or 4 for the RTX PRO 4500). That can change which board is suggested: 56 chat users on Llama 3.1 8B move from 1 × RTX PRO 6000 to 2 × L40S. A Server panel under the answer gives what goes around those GPUs:

- **CPUs:** two sockets with PCIe Gen5 and a base clock of 2.0 GHz or more. Cores follow the AI worker nodes HPE builds for [HPE Private Cloud AI](https://www.hpe.com/us/en/collaterals/collateral.a50009216enw.html): 32 physical cores per GPU in a 2- or 4-GPU server and 16 per GPU in an 8-GPU one (2 × 32-core CPUs for 2 GPUs, 2 × 64-core for 4 or 8), and 16 per GPU at any count for the L4 and RTX PRO 4500. NVIDIA's own floor is 6 per GPU. In the Servers view the build starts with **one CPU**, so the GPUs, memory and serving process share one NUMA node, and goes to two only when it must: the server takes two processors only (DL380a Gen12, XD685), a GPU sits in a slot wired to CPU 2 (from each server's riser tables in its US QuickSpecs), or the cores won't fit in the largest CPU the server takes. With two, the GPUs split evenly across the sockets. A build whose cores exceed what the server's CPUs offer is flagged.
- **Recommended minimum system memory:** twice the GPU memory, as NVIDIA recommends. In the GPU view, how it's made up from memory modules is left to the vendor. In the Servers view the build makes it from the server's own RDIMMs. Memory is costly, so by default it does not fill every channel: it takes the smallest modules the server takes, as few as reach the minimum, one per channel, so that much memory lands on as many channels as it can. A larger module is used only when the smallest can't reach the minimum at one per channel, and two per channel only when one can't. **System memory** in Advanced settings (URL key `mm`) trades cost against memory speed: **Least memory** (`mm=least`) takes the fewest GB that reach the minimum, putting two DIMMs on some channels where that is cheaper, which slows the memory (2 × RTX PRO 6000 in a DL380 Gen12: 384 GB instead of 512; 8 × H200 NVL in a DL380a Gen12: 2,304 GB instead of 4,096); **One per channel** is the default above; **Every channel** (`mm=all`) fills every channel, as NVIDIA's guide asks, for the full bandwidth. Each CPU holds the same DIMMs, a count HPE's population rules allow. The row says how many channels that fills and, when not all, flags it with roughly the share of the CPU's memory bandwidth it leaves; fill more channels if the CPU offloads KV cache or does heavy work of its own. Each server's channels, DIMMs per channel and module sizes come from its US QuickSpecs (the catalog's `mem` field). The DIMM counts per CPU (`pop`) come from the server's table in HPE's memory population rules for its processor family (`rules`). Xeon 6 servers take 1, 2, 4, 8, 12 or 16 DIMMs per CPU, with no 6, so a 6-channel build there becomes 8.
- **Slots and switches:** each GPU in an x16 slot of its own PCIe generation, behind PCIe Gen5 switches when there are 8.
- **Workload storage: the usable NVMe capacity the model needs**, not a drive configuration (drives and RAID are the vendor's choice): two copies of its weights (the version serving and the next one downloading) and 100 GB for images, caches and the engine's own logs, kept under 80% full, beside a separate boot volume. Kept records of prompts and replies are not included. What offloading KV cache to disk (NVIDIA Dynamo) would add, at least the larger of 100 GB and the GPUs' KV cache, is in the tooltip, since few single servers do it. NVIDIA's own guidance, one NVMe drive of at least 1 TB per socket, is in the tooltip.

NVIDIA's guide also covers network cards, remote management and TPM; the page leaves those to the conversation with the customer. The HGX H200, HGX B200 and HGX B300 come as whole systems from their manufacturer, so their CPUs, memory and storage are left to its spec sheet. The AMD boards are left out while Server is set to NVIDIA guidance, since the guide is written for NVIDIA GPUs; deleting `guide:false` from a board's entry in `GPUS` brings it back, sized by the same rules as a stand-in (the MI355X, a whole 8-GPU system, is left to its spec sheet like the HGX systems). These are planning minimums, not a certification: a server is NVIDIA-Certified only if it is on [NVIDIA's list](https://docs.nvidia.com/certification-programs/latest/nvidia-certified-systems.html). With Server left on GPUs only, the GPUs are sized as if the option were not there.

## Use it

Open `index.html` in a browser for text, `vision.html` for images and video, or `agents.html` for multi-step agents. Each is one self-contained file that needs no server.

## Run it in a container

The image is nginx plus those two files, about 20 MB, running as a non-root user on port 8080.

```bash
docker compose up --build
```

Then open <http://localhost:8080>. The same image works anywhere a container runs:

```bash
docker build -t llm-inference-estimator .
docker run --rm -p 8080:8080 --read-only --tmpfs /tmp llm-inference-estimator
```

A prebuilt image for amd64 and arm64 is published to GHCR by the [Container workflow](.github/workflows/container.yml) on every merge to `main` (`:latest` and `:sha-<commit>`) and on every `v*` tag (`:1.2.3`, `:1.2`):

```bash
docker run --rm -p 8080:8080 --read-only --tmpfs /tmp ghcr.io/nvme101010/llm-inference-estimator:latest
```

`/healthz` answers `200 ok` for health checks. The page loads its two fonts from Google Fonts; without internet access it falls back to system fonts and everything else works offline.

### Kubernetes

[`deploy/k8s`](deploy/k8s) holds a Deployment (2 replicas, non-root, read-only root filesystem, no capabilities, readiness and liveness probes on `/healthz`, 10m CPU and 16 Mi memory requested), a Service on port 80, a PodDisruptionBudget, and an optional Ingress. Apply it from the repository or straight from GitHub:

```bash
kubectl apply -k "https://github.com/nvme101010/LLM-Inference-Estimator//deploy/k8s?ref=v1.16.0"
```

Then port-forward to try it (`kubectl port-forward svc/llm-inference-estimator 8080:80`) or set the host in `ingress.yaml` and add it to the kustomization. The image runs two nginx workers regardless of node size, so the 32 Mi limit holds everywhere.

## Share a sizing

- **Download summary** saves a one-page report of the recommendation, the inputs, every board compared and the assumptions. Open it and choose Print to save it as a PDF.
- **Copy link** appears when the page is served from the web, for example GitHub Pages. The address holds every setting, so the link opens the same scenario. With several models, model 1's settings keep their keys, models 2 to 4 use the same keys with the model's number appended (`m2`, `u2`, …), and `e` says which model's tab is open; a one-model link is as it always was.

Both record the estimator's version (`v=` in the link). A link made with an older version opens with a note listing what has changed in the figures since, and the image tag to run to see them as they were (`ghcr.io/nvme101010/llm-inference-estimator:<version>`). Links made before versions were recorded are treated as 1.0.3.

When a release changes what the figures come to, bump `VERSION` in `index.html`, add a line to `CHANGES` saying what changed, and tag the release with the same version.

## Accuracy

Model and board data as of October 2026. These are planning estimates, not benchmarks. Memory figures follow each model's published architecture, and board memory is the size on the box, with 90% treated as usable (vLLM's default limit).

Speed and first-token times come from a roofline model: each board's datasheet memory bandwidth and dense compute, times the shares of them serving reaches, plus vLLM's fixed costs per step and per request. Those shares and costs are fitted to 295 published benchmark points (NVIDIA NIM and SemiAnalysis InferenceX: Llama 3.1 8B, Llama 3.3 70B and gpt-oss-120b on H200, B200 and L40S), with a further factor for AMD's software stack fitted to MI355X runs. The figures are averages over steady traffic at the server: they leave out the network round trip, and bursts of traffic make the wait for a first token longer.

**Measured error.** Every figure here comes from benchmarks the fit did not see: each group of benchmarks was predicted by a fit made without it.

- **Speed per user** lands at 1.02 × measured (80% of points between 0.80 and 1.30, 77% within ±25%). The page shows that spread as the **likely** range, and judges the speed goal at its low end, so a setup it passes over-promised by more than 25% on 3 of 295 benchmark points.
- **First token** with nothing queued lands at 1.03 × measured (80% between 0.65 and 1.49), and the goal is judged at the slow end of that range. The wait for other users' prompts under load is modelled; no benchmark here tests it.
- **AMD:** with the ROCm factor fitted on one model's MI355X runs, the other model's land at 0.99 × measured (80% between 0.85 and 1.25).
- **Memory:** where the page says a load won't fit, the engine held requests back for want of cache space in 18 of 20 cases.

Boards with no benchmark of their own (L4, the RTX PRO cards, H200 NVL, B300, MI350P) rest on the same fitted shares applied to their datasheets. The page marks their speed and first-token figures **extrapolated**, in the headline and the board table, and the summary stars them. Real results vary with the serving engine and its settings: before committing to hardware, confirm with a load test at your request rate (for example `vllm bench serve` against vLLM or SGLang).

Method, the fitted constants, sources, caveats and every point: [validation](validation/README.md). After a change to the model, refit with `node validation/fit.mjs --apply` and recheck with `node validation/compare.mjs --write`. `node validation/sweep.mjs` lists which sizings changed since the last release.
