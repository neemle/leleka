# Leleka — постановка задачі та цілі проєкту

**Статус:** проєктний документ v0.2  
**Дата:** 2026-10-02, поправка 2026-12-16  
**Тип:** окремий проєкт, натхненний Strata  
**Робоча назва:** `leleka-api`

> **Поправка власника від 2026-12-16 (STRA-496).** Проєкт — не форк Strata: vendored-дерево `engine/strata/` вилучене, рушій написаний заново на Rust/CUDA. Правильне слово про зв'язок із Strata — «натхненний», а не «форк» і не «порт»; з апстріма беруться лише ідеї. Рядки, що досі буквально збігаються з рядками Strata, лишаються під її MIT-атрибуцією (`third_party/strata/UPSTREAM.md`). Текст нижче не переписаний: це запис станом на 2026-10-02, з його формулюваннями про форк і етап M0.

## 1. Мета проєкту

Створити production-ready inference runtime для локального та орендованого GPU-обладнання, оптимізований для автономних Codex-агентів із довгим контекстом.

Результат має:

1. давати максимально можливу кількість коректно згенерованих токенів за секунду;
2. підтримувати один потік із контекстом 256K (рішення власника 2026-10-26: режими 2×256K і 1×512K зняті, див. 4.1);
3. масштабуватися горизонтально на кілька орендованих GPU-серверів;
4. працювати з Codex без зовнішнього compatibility bridge;
5. зберігати якість моделі та достовірність tool calls;
6. розгортатися однією командою на чистому Linux-сервері з NVIDIA GPU;
7. дозволяти відтворювати й перевіряти кожне заявлене прискорення;
8. після завантаження й перевірки моделі створювати придатний для запуску стиснений артефакт; цільовий GPU-шлях тримає стиснені ваги у VRAM і декодує потрібні блоки CUDA-декодером перед обчисленням.

Основна модель першого етапу — **Qwen3.8-Flash-Next IQ3_S**. Основне цільове обладнання — **RTX 5090 32 GB + Ryzen 9 9950X3D + 128 GB RAM**.

## 2. Проблема

Поточна Strata вже забезпечує високу швидкість Qwen3.8-Flash-Next, але має обмеження для production-використання з Codex:

- немає нативного повного `/v1/responses` API;
- `text.format` і structured output підтримуються не повністю;
- помилка логування або заповнений диск можуть обірвати SSE до `finish_reason`;
- сервер обслуговує один запит за раз;
- немає production scheduler для кількох GPU-вузлів;
- Python control plane ускладнює автономне розгортання й контроль процесів;
- експертний кеш, KV cache та speculative decoding оптимізуються окремо, без єдиного performance budget;
- дослідження `koference` ще не інтегровані в inference engine;
- можливість Value-Only Cache для Qwen3.8 не перевірена.

Проєкт має усунути ці обмеження та перетворити Strata на керований, вимірюваний і горизонтально масштабований runtime.

## 3. Вихідна база

### 3.1 Strata

- C++20 inference engine;
- CUDA backend для NVIDIA;
- HIP backend для AMD;
- native quantized kernels;
- expert cache у VRAM із CPU-обчисленням cache misses;
- MTP і suffix speculative decoding;
- KV streaming між RAM і VRAM;
- формати KV: FP16, INT8, Q4_0, K8V4;
- conversation/prefix cache;
- підтримка Qwen3.8-Flash-Next, Coder і Swift;
- активний upstream, який потрібно регулярно синхронізувати.

### 3.2 Поточний виміряний baseline

Поточна конфігурація:

- Qwen3.8-Flash-Next IQ3_S;
- 1 слот;
- контекст 256K;
- INT8 KV;
- 32K KV resident у VRAM, решта через KV streaming;
- MTP `spec=4`;
- RTX 5090 32 GB.

Орієнтири з поточного журналу реального агентного трафіку:

- медіана decode для останніх 100 запитів із prompt ≥50K та output ≥200: **118 ток/с**;
- 10–90 перцентиль: **81–138 ток/с**;
- cold prefill великих prompt: приблизно **5,4–5,9 тис. ток/с**;
- expert-cache hit rate: переважно **90–96%**;
- медіанний draft acceptance: приблизно **70%**.

Ці числа є початковими орієнтирами. Офіційний baseline проєкту має бути повторно зафіксований контрольованим benchmark harness.

### 3.3 Koference

Проєкт `koference` уже містить:

- формат прогресивного стиснення KAR;
- CUDA-декодер KAR;
- виміряну швидкість декодування великих tensor blocks;
- окреме кодування expert bank, dense matrices і PLE lookup tables;
- `kar_decode_rows()` для декодування лише потрібних рядків PLE;
- дослідження resident/offload режимів;
- scheduler і memory planner;
- activation tracing та quality/speed harness;
- результати rate-distortion і перевірки якості на реальній Qwen3.8-Flash-Next.

### 3.4 Ресурси проєкту

- локальна RTX 5090 32 GB для розробки й профілювання;
- 128 GB системної RAM;
- доступ до орендованих NVIDIA GPU-серверів для масштабних тестів;
- готові Qwen3.8 GGUF-квантизації;
- реальний довготривалий workload Codex + LeaseVibe MCP;
- можливість збирати request/response, performance і quality telemetry;
- AI-assisted розробка, тому обсяг ручного переписування коду не є основним обмеженням;
- наявний дослідницький код `koference`, який можна переносити в C++/CUDA engine.

## 4. Обов'язкові вимоги

### 4.1 Контекст і паралельність

Обов'язковий режим один: `1 × 256K` — один агентний потік із контекстом 256K (рішення власника 2026-10-26; раніше хартія вимагала ще `2 × 256K` і `1 × 512K`, ці режими зняті).

Кілька сесій обслуговуються **мультиплексором**, а не continuous batching: двигун виконує один запит за раз із повним контекстом, а перемикання між сесіями дешеве завдяки префікс-кешу (стан сесії відновлюється з кешу, див. G8). Batching на одній карті не дає виграшу для агентських запитів із довгим контекстом і не вимагається.

### 4.2 Якість

- Жодна lossy-оптимізація не вмикається за замовчуванням без окремого quality gate.
- Зміни API, scheduler, Rust control plane та non-lossy kernels повинні зберігати результат у межах визначеної числової похибки або давати ідентичний greedy output.
- Lossy-зміни перевіряються окремо на perplexity, long-context retrieval, tool calling і завершенні реальних задач.
- Помилка або деградація не можуть приховуватися усередненням кількох benchmark-наборів.

### 4.3 Відтворюваність

Кожен performance result повинен містити:

- commit engine і control plane;
- модель, quant і digest файлів;
- GPU, driver, CUDA toolkit і power limit;
- параметри контексту, KV, slots, batch і speculation;
- cold/warm стан кешів;
- prompt/output token counts;
- TTFT, prefill tok/s, decode tok/s і end-to-end wall time;
- draft acceptance, expert-cache hit і KV-streaming hit;
- середнє, медіану, перцентилі та довірчий інтервал;
- результат quality gate.

### 4.4 Мінімальний значущий приріст

- Повторюване покращення від **1%** вважається корисним.
- Зміна приймається як performance improvement лише після парного A/B тесту.
- Для змін порядку 1% потрібно щонайменше 30 повторів або достатня кількість парних вимірів для вузького довірчого інтервалу.
- Результат не приймається, якщо приріст швидкості компенсується неприйнятною втратою якості або нестабільністю.

## 5. Цільова архітектура

```text
Codex / OpenAI-compatible clients
                │
                ▼
Rust control plane
  ├─ /v1/responses
  ├─ /v1/chat/completions
  ├─ /v1/messages
  ├─ structured output / text.format
  ├─ SSE, cancellation, backpressure
  ├─ auth, health, readiness, metrics
  ├─ request routing and queues
  └─ worker lifecycle management
                │
                ▼
C++20/CUDA Strata engine fork
  ├─ native quantized inference
  ├─ expert cache and cache-miss paths
  ├─ MTP / suffix speculation
  ├─ KV streaming and Value-Only experiments
  ├─ session multiplexer (one request at a time, sessions switched through the prefix cache)
  └─ Koference/KAR kernels
                │
                ▼
GPU / RAM / local NVMe model storage
```

Python залишається offline-інструментом для:

- завантаження й конвертації моделей;
- calibration;
- KAR packing;
- дослідницьких експериментів;
- формування eval-наборів.

Production serving не повинен залежати від Python runtime.

## 6. Цілі проєкту

### G1. Надійний нативний API для Codex

Реалізувати в Rust control plane:

- OpenAI Responses API;
- Chat Completions API;
- Anthropic Messages API;
- streaming і non-streaming режими;
- tool calls;
- reasoning content;
- `text.format` і structured output;
- коректні `finish_reason` та terminal events;
- cancellation і timeout;
- обмеження розміру запитів;
- health, readiness і status endpoints.

**Критерій приймання:** записані реальні Codex-сесії відтворюються через Rust control plane без protocol errors, втрачених tool calls або незавершених SSE streams.

### G2. Простий deployment

Підготувати versioned OCI image і один керівний executable.

Deployment повинен:

- запускатися однією командою;
- автоматично визначати GPU і допустимий memory plan;
- використовувати зовнішній model volume;
- підтримувати конфігурацію через файл та environment variables;
- мати readiness лише після повного завантаження моделі;
- коректно завершувати й перезапускати worker;
- не вимагати ручного встановлення Python dependencies.

**Критерій приймання:** чистий Linux GPU-вузол після встановлення драйвера запускає готовий endpoint однією командою; модель не завантажується повторно після перезапуску контейнера.

### G3. Єдиний performance harness

Створити benchmark suite для:

- raw engine;
- HTTP/SSE control plane;
- cold і warm prefill;
- decode без speculation;
- MTP і suffix speculation;
- 1×256K;
- коротких, довгих, повторюваних і реальних agent outputs;
- single-slot latency та вартість перемикання між сесіями (відновлення з префікс-кешу);
- RAM, VRAM, PCIe і NVMe traffic.

**Критерій приймання:** будь-яку оптимізацію можна перевірити однією командою та отримати machine-readable JSON і Markdown-звіт.

### G4. Максимізація speculative decoding

Оптимізувати:

- розмір MTP verify window;
- адаптивний вибір speculation depth;
- перемикання між MTP і suffix drafts;
- workload-specific policy без зміни якості;
- взаємодію speculation з expert cache і multi-token CPU kernels.

**Критерій приймання:** приріст decode tok/s на реальному agent workload підтверджений A/B тестом; greedy output або quality gate не погіршується.

### G5. Оптимізація GPU kernels і memory traffic

Виконати профілювання Nsight Systems/Compute та оптимізувати:

- quantized GEMV/MMQ;
- QSA attention;
- KV append/read;
- synchronization points;
- CUDA Graph capture;
- allocations і staging buffers;
- kernel fusion;
- compile flags, LTO та спеціалізацію під `sm_120`;
- overlap CPU, PCIe і GPU work.

**Критерій приймання:** кожна прийнята зміна має профіль до/після та не створює нової глобальної синхронізації в hot path.

### G6. Інтеграція Koference/KAR

Цільовий ланцюг розгортання: `fetch` → перевірка SHA-256 джерела → `prepare` у KAR-2 з provenance та digest → перевірка архіву → передача стисненого представлення на GPU → декодування потрібних блоків на GPU → multiply. Початковий IQ3_S сам уже квантований; перекодування до KAR не можна вважати збереженням якості без окремих вимірювань. Поки quality gate KAR не пройдено, базовий IQ3_S шлях залишається контрольним і жодне lossy-перетворення не стає типовим режимом.

Перевірити й реалізувати окремо:

1. KAR для expert cache misses;
2. GPU decode стисненого експерта з подальшим GPU multiply;
3. прогресивні рівні точності для hot/cold experts;
4. `kar_decode_rows()` для PLE;
5. окремий rate budget для expert bank, dense matrices і PLE;
6. scheduler, який перекриває decode, transfer і multiply.

**Критерій приймання:** інтегрований шлях швидший за поточний CPU cache-miss path на однаковій якості та не збільшує median latency при високому cache hit.

### G7. Value-Only Cache для Qwen3.8

Два явні режими конфігурації кешу: `with-key` (контрольний KV cache) і `without-key` (експериментальний Value-Only). Режим без K не означає видалення окремих QSA indexer keys. Артефакт моделі, параметри перетворення `Wq_keyless` і вибір режиму мають бути прив'язані до digest та журналу вимірювань.

Дослідити retrofit методу Keyless Attention:

1. витягнути `Wq`, `Wk`, `Wv` для 12 QSA-шарів;
2. знайти найкраще algebraic/least-squares перетворення `Wq_keyless`;
3. виміряти residual у weight space;
4. перевірити attention logits і layer outputs на реальних activation traces;
5. за потреби навчити лише routing matrices, залишивши решту моделі замороженою;
6. реалізувати Value-Only kernel у Strata;
7. перевірити повну модель на 256K (512K більше не вимагається).

Очікувана економія INT8 K:

- 1×256K: приблизно **1,55 GiB**;
- 2×256K: приблизно **3,1 GiB**;
- 1×512K: приблизно **3,1 GiB**.

Окремі QSA indexer keys зберігаються.

**Критерій приймання:** режим проходить quality gate і дає вимірюваний виграш у пам'яті; швидкість і якість публікуються незалежно одна від одної. Якщо quality gate не пройдено, режим залишається експериментальним і не вмикається за замовчуванням.

### G8. Мультиплексор сесій (замість continuous batching)

Рішення власника 2026-10-26: batching неефективний, потрібен мультиплексор.

Реалізувати (частина вже є: черга шлюзу і префікс-кеш; решта — окремі таски):

- один запит виконується за раз з повним 256K контекстом;
- окремий cache namespace для кожної сесії, перемикання сесій через відновлення зі префікс-кешу (RAM, далі SSD);
- fair scheduling між сесіями, пріоритет latency через конфігурацію;
- контроль VRAM/RAM admission до запуску запиту;
- ізоляція: стан однієї сесії не потрапляє в іншу.

**Критерій приймання:** дві сесії, що чергуються, не пошкоджують стан одна одної, не блокують control plane, а вартість перемикання (TTFT після повернення в сесію) виміряна й обмежена відновленням кешованого префікса.

### G9. Горизонтальне масштабування

Створити fleet scheduler для кількох GPU-вузлів:

- реєстрація worker nodes;
- health і capacity discovery;
- sticky routing за conversation/prefix cache;
- least-loaded routing для нових сесій;
- backpressure;
- retry лише до початку видимого stream або через явний resumable protocol;
- graceful drain вузла;
- централізовані метрики;
- окреме зберігання model artifacts і runtime images.

**Критерій приймання:** додавання нового вузла збільшує доступну concurrency без зміни клієнтської конфігурації; активні сесії не мігрують без явного механізму перенесення state.

### G10. Телеметрія для аналізу й подальшого tuning

Логувати в структурованому форматі:

- request metadata;
- response metadata;
- optional full request/response capture;
- token counts;
- TTFT і wall time;
- prefill/decode tok/s;
- speculation source, depth і acceptance;
- expert-cache hit/miss;
- KV hit/transfer;
- GPU/CPU/RAM/VRAM usage;
- tool calls і protocol termination;
- model/config/build identifiers.

Secrets і credentials мають вилучатися до запису. Full payload capture вмикається окремо для дослідницького середовища.

**Критерій приймання:** кожну повільну або невдалу відповідь можна пов'язати з конкретним request, engine run, конфігурацією й ресурсним профілем.

## 7. Quality gates

### Gate A — protocol

- 100% terminal SSE events;
- жодного stream без `finish_reason`;
- tool-call arguments не втрачаються і не змінюються;
- structured output проходить schema validation;
- cancellation не залишає slot зайнятим.

### Gate B — deterministic inference

Для non-lossy змін:

- greedy output повинен збігатися з baseline або;
- відхилення tensor outputs має вкладатися в наперед визначений numerical tolerance.

### Gate C — model quality

Для lossy змін:

- perplexity;
- long-context needle/retrieval на різних глибинах;
- код, документи, арифметика й cross-reference;
- tool selection і tool arguments;
- завершення реальних LeaseVibe-задач;
- відсутність fluent nonsense, порожніх відповідей і повторюваних циклів.

Рішення приймається за кожною категорією окремо. Загальна середня оцінка не може приховати провал категорії.

### Gate D — performance

- парний A/B;
- однакові prompts і sampling settings;
- прогрітий та cold режими розділені;
- однакові power/clock conditions;
- звіт про розподіл, а не лише найкращий результат;
- зміна якості враховується поруч із приростом швидкості.

### Gate E — stability

- тривалий soak із реальним agent workload;
- заповнення диска, обрив клієнта й timeout не ламають worker;
- control plane відновлюється після crash worker;
- відсутні витоки VRAM/RAM між запитами;
- сесії, що мультиплексуються, ізольовані (стан однієї не потрапляє в іншу).

## 8. Етапи реалізації

### M0. Fork і baseline

- створити окремий fork Strata;
- зафіксувати upstream commit;
- відокремити generated/runtime files від source tree;
- додати reproducible build;
- зафіксувати baseline 1×256K;
- створити performance ledger.

**Результат:** відтворювана точка порівняння.

### M1. API reliability

- виправити завершення SSE при помилках логування;
- додати native Responses API;
- реалізувати `text.format`;
- додати structured telemetry;
- закрити відомі Codex/MCP failures.

**Результат:** Codex працює без bridge і без automatic-review protocol failures.

### M2. Rust control plane

- перенести production API й process supervision;
- створити differential replay проти Python server;
- додати deployment image;
- провести soak і performance comparison.

**Результат:** production serving не залежить від Python.

### M3. Safe performance work

- speculation policy;
- sync removal;
- CUDA Graph і buffer reuse;
- KV/expert-cache memory planner;
- compile specialization;
- 1×256K optimization.

**Результат:** накопичений підтверджений приріст без зміни якості.

### M4. Мультиплексор сесій

- одна сесія виконується за раз, перемикання через префікс-кеш;
- fair scheduling, admission control;
- вимір вартості перемикання.

**Результат:** кілька агентів обслуговуються по черзі без втрати стану.

### M5. Experimental memory architecture

- KAR integration;
- PLE row decode;
- GPU cache-miss path;
- Value-Only Cache feasibility.

**Результат:** окремі experimental profiles із чесними quality/performance звітами.

### M6. Fleet

- node agent;
- central scheduler;
- sticky routing;
- autoscaling hooks;
- multi-node load test.

**Результат:** горизонтальне масштабування на орендованих серверах.

## 9. Перший backlog

1. Створити fork і чистий source checkout.
2. Зафіксувати build provenance та baseline configuration.
3. Зібрати golden corpus реальних Codex request/response streams.
4. Виправити залежність protocol completion від запису логів.
5. Реалізувати native `/v1/responses` і `text.format`.
6. Додати machine-readable performance ledger.
7. Створити Rust control plane skeleton із health/status/SSE.
8. Реалізувати differential replay Python vs Rust.
9. Побудувати контрольований benchmark для speculation depth.
10. Провести Nsight profile одного cold і одного warm agent turn.
11. Реалізувати offline Keyless least-squares feasibility probe.
12. Додати окремий експеримент `K4V8` для визначення чутливості K.
13. Оформити стабільний C ABI для libkar.
14. Порівняти CPU expert miss із KAR GPU miss на однаковому expert block.
15. Спроєктувати memory admission для 1×256K і кількох кешованих сесій (мультиплексор).

## 10. Межі першої версії

Перша production-версія повинна підтримувати:

- Linux;
- NVIDIA RTX 50xx;
- один GPU на worker;
- Qwen3.8-Flash-Next IQ3_S;
- 1×256K;
- native Codex Responses API;
- Rust control plane;
- structured telemetry;
- відтворюваний OCI deployment.

HIP/AMD, multi-GPU всередині одного worker, Value-Only Cache і KAR додаються після стабільного baseline та мають власні quality gates.

## 11. Definition of Done

Проєкт досяг основної мети, коли виконані всі умови:

1. Qwen3.8-Flash-Next працює в режимі 1×256K з мультиплексором сесій.
2. Codex підключається напряму через native Responses API.
3. MCP tool calls, automatic approval review і structured output працюють стабільно.
4. Production endpoint не залежить від Python runtime.
5. Є one-command deployment на орендованому NVIDIA GPU-вузлі.
6. Є reproducible performance і quality harness.
7. Жоден заявлений приріст не базується на одиничному best run.
8. Накопичені оптимізації дають вимірюваний приріст speed або throughput без неприйнятної втрати якості.
9. Кілька вузлів об'єднуються одним scheduler із sticky routing і backpressure.
10. Усі experimental режими мають чіткий статус: `rejected`, `experimental` або `production`.

## 12. Принцип прийняття рішень

Пріоритет визначається так:

1. коректність і завершення задач;
2. якість моделі;
3. end-to-end task throughput;
4. decode і prefill throughput;
5. використання VRAM/RAM;
6. простота deployment і масштабування.

Оптимізація, що дає 1% і стабільно проходить gates, зберігається. Оптимізація з великим синтетичним прискоренням, яка не покращує реальний agent workload, не входить до production profile.
