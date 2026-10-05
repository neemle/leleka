# Strata: застосунок для локальних і віддалених моделей

**Статус:** архітектура продукту; початкова реалізація desktop, 2026-10-04.
**MCP:** STRA-36, епік STRA-37; desktop STRA-48/49, remote STRA-50–53.

Цей документ описує запит користувача на macOS, Windows і Linux застосунок із
автоматичною підготовкою моделей. Він доповнює [PROJECT_CHARTER](../PROJECT_CHARTER.md),
але не оголошує завершеними Linux milestones або реалізованими нові платформи.
Порядок пріоритетів незмінний: коректність, якість, швидкість виконання задачі.
Активне користувацьке випробування продовжується без змін runtime.

## 1. Що отримує користувач

Основний сценарій: **вибрати модель → підготувати для цього комп'ютера → запустити**.
Застосунок сам визначає сумісні рушії, завантажує потрібні компоненти й модель,
оцінює пам'ять, створює придатне представлення та перевіряє його. Показує прогрес,
можливість продовжити перерване завантаження і конкретну причину несумісності.

Основні розділи:

- **Моделі:** каталог, локальний імпорт, версії, розміри оригіналу й підготовлених
  варіантів, ліцензія, сумісність, результати перевірки якості.
- **Запуск:** модель, контекст, паралельні запити, режим швидкості/енергії,
  фактичний пристрій виконання та оцінка пам'яті.
- **Діалог і API:** простий playground та endpoint для зовнішнього harness.
- **Підготовка:** відновлювані download/conversion/compression/validation jobs.
- **Стан:** TTFT, prefill/decode, токени, RAM/VRAM, черга, помилки. Тексти запитів
  не потрібні для стандартної телеметрії.
- **Комп'ютери:** локальний пристрій або явно підключений приватний сервер.

CLI має ті самі можливості на всіх трьох ОС. GUI можна закрити, залишивши
сервер працювати; команда зупинки явна. Автозапуск вмикається користувачем.
Запропоновані команди, ще не поточний контракт CLI:

```text
strata model add <source>
strata model prepare <model> --quality preserve
strata run <model> --device auto
strata jobs watch <id>
strata status --json
strata stop
```

## 2. Спільне ядро й інтерфейси ОС

```mermaid
flowchart TD
    M[macOS: Avalonia + OS integration] --> C[Спільний protobuf / gRPC API]
    W[Windows: Avalonia + OS integration] --> C
    L[Linux: Avalonia + OS integration] --> C
    CLI[Спільний Rust CLI] --> C
    C --> D[Rust service: моделі, jobs, lifecycle, planner]
    API[Responses HTTP / SSE] --> D
    D --> A[Node agent: local loopback або SSH tunnel, gRPC]
    A --> S[Strata worker]
    A --> G[Загальний worker: llama.cpp]
    A --> N[Платформні workers: Core ML / Windows ML / OpenVINO]
    S --> H[CPU / GPU / NPU відповідно до можливостей worker]
    G --> H
    N --> H
```

| Платформа | Пропонований UI | Інтеграція |
| --- | --- | --- |
| macOS | Avalonia, C#/.NET | системні меню й діалоги, shortcuts, Keychain, accessibility, power/sleep |
| Windows | Avalonia, C#/.NET | системні діалоги, credentials, notifications, signed installer |
| Linux | Avalonia, C#/.NET | portals, desktop integration, Secret Service; CLI/headless незалежний від desktop |

**Рішення реалізації 2026-10-04:** спільний Avalonia UI замінює початкову
пропозицію трьох окремих SwiftUI/WinUI/GTK оболонок. Rust містить portable
контракти й планувальник; UI містить представлення та платформні інтеграції.
Контроли Avalonia не означають автоматичної нативної інтеграції кожної ОС:
меню, accessibility, сховища секретів, power/sleep перевіряються окремо.
Поточний desktop використовує дочірній Rust node і спільний gRPC/HTTP2 контракт;
JSON schema v1 для inventory/planner передається всередині protobuf envelopes. Див. [desktop README](../desktop/README.md).

**Уточнення користувача 2026-10-04:** management та application-to-worker
transport — спільний версійований protobuf/gRPC контракт для локальних і
віддалених вузлів. Це замінює попередню пропозицію окремого локального JSON-RPC.
Локальний agent є звичайним вузлом пулу: authenticated loopback без SSH;
віддалений — той самий API через SSH tunnel. C# UI та Rust CLI/service
використовують клієнти, згенеровані зі спільної схеми. Desktop уже використовує цей контракт для inventory/planner. Самостійні CLI
команди з JSON збережені для користувачів консолі.
Job events мають sequence number; після reconnect клієнт отримує snapshot і
подальші події. Ваги, tensors і виклики окремих шарів не проходять через gRPC
під час inference: обчислення залишаються всередині worker.

Inference HTTP/SSE — окремий стабільний контракт: tool calls, reasoning,
cancellation, terminal events та usage. Backend adapter повинен реально
підтримати кожну заявлену capability. Простий chat endpoint не є доказом повної
сумісності Responses або harness.

## 3. Автовибір прискорення, включно з офісним ноутбуком

**NPU — повноцінна ціль планувальника.** Для ноутбука без дискретної GPU
порівнюємо сумісні NPU-only, iGPU, CPU SIMD та hybrid plans. Мета — найкращий
виміряний результат для вибраної моделі за заданих обмежень, включно з батареєю
й температурою. Не вимагаємо одночасно завантажити всі пристрої до 100%.

Визначаємо фактичне обладнання та доступність runtime:

- CPU ISA, OS-enabled registers, ядра, RAM, bandwidth, NUMA; AVX2/AVX-512/VNNI
  або ARM SIMD лише за наявності відповідних можливостей. Portable binary
  вибирає спеціалізовані kernels під час запуску.
- GPU, backend, driver, device features, доступна пам'ять, unified/discrete
  memory, підтримувані quant formats і kernels.
- NPU, runtime/provider, підтримувані operators, shapes, precision, context,
  compilation/cache constraints; фактичний розподіл graph між пристроями.
- Живлення, memory pressure, температурний режим і резерв для ОС та інших програм.

AVX не закінчується з появою NPU: Core Ultra також має AVX2.
Перевіряємо capabilities конкретного SKU, а не правило «покоління 14/15».
[Intel AVX2](https://edc.intel.com/content/www/us/en/design/products/platforms/details/meteor-lake-u-p/core-ultra-processor-datasheet-volume-1-of-2/002/intel-advanced-vector-extensions-2-intel-avx2/).

| Обладнання | Початковий шлях | Наступні кандидати |
| --- | --- | --- |
| Apple Silicon | Metal GPU + ARM CPU через загальний engine | Core ML/ANE для сумісного graph та precision |
| Windows/Linux + NVIDIA | CUDA | CPU/GPU offload за memory plan |
| Windows офісний ноутбук з NPU | доступні CPU/iGPU та NPU providers | NPU-only і hybrid prefill/decode, за підтримки моделі |
| AMD/Intel GPU | кваліфікований backend загального engine | HIP/SYCL/Vulkan за відповідною support matrix |
| CPU-only | спеціалізований SIMD backend | threads/batch/cache tuning під RAM bandwidth |

Windows сам по собі не обмежує модель CPU: CUDA доступна й на Windows.
Metal, CUDA та CPU шляхи вже існують у
[llama.cpp](https://github.com/ggml-org/llama.cpp), але їхня інтеграція й перевірка
в нашому застосунку — окрема робота.
[Core ML](https://developer.apple.com/documentation/coreml/mlcomputeunits)
дозволяє системі використовувати CPU/GPU/Neural Engine. Це не означає, що
довільний graph повністю виконається на ANE.
[Windows ML](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/overview)
надає execution providers для CPU/GPU/NPU; вимоги ОС/драйверів і підтримка
моделі перевіряються для конкретного provider.

Hybrid execution практично існує: AMD описує LLM режими з NPU prefill і GPU
decode. Однак список моделей, quantization і допустимий контекст обмежені
конкретним пакетом; їх не переносимо на наш 256K Qwen автоматично.
[Ryzen AI model list](https://ryzenai.docs.amd.com/en/main/llm_list.html).

### Рекомендації за обсягом пам'яті та конкретним обладнанням

Каталог пропонує кілька придатних конфігурацій для фактичного комп'ютера,
включно з GPU класів 8, 12, 16, 24, 32 GiB та іншими значеннями. Ці класи —
групування для UI, не жорстка таблиця «стільки VRAM = така модель».
Окремо враховуємо total/free VRAM, доступну RAM, unified memory, GPU architecture,
bandwidth, CPU, driver/backend і вартість передач/offload. В unified memory
не додаємо один і той самий фізичний pool двічі як RAM плюс VRAM.

Memory plan включає resident weights/experts, KV за заданим контекстом і
паралельністю, activations, scratch/decoder workspace, runtime overhead,
пік завантаження та резерв для desktop/ОС/інших процесів. Невеликий архів
сам по собі не означає, що модель поміститься під час виконання.

Картки рекомендованих варіантів показують:

- модель і quant, точний device/backend, контекст і кількість запитів;
- повне розміщення на GPU або частковий offload у RAM/CPU;
- оцінку steady/peak RAM і VRAM та запас, статус якості;
- швидкість лише з релевантних вимірів або явну позначку «ще не виміряно»;
- дії «Запустити» та «Перевірити бенчмарком на моєму комп'ютері».

Приклад вибору для 8/16 GiB: перевірити компактну модель повністю на GPU та
більшу з частковим offload, якщо вистачає RAM і backend це підтримує. Це
кандидати для порівняння, а не гарантія конкретного розміру моделі/контексту.
Коротший контекст, інша модель або агресивніша quantization пропонуються як
окрема альтернатива зі зміненими умовами, без прихованої заміни вибору.
Якщо придатного плану немає, пояснити дефіцит ресурсу й запропонувати меншу
модель або явно налаштований remote endpoint.

Результати RTX 5090 не переносяться як виміряна швидкість на інші карти.
Обмеження allocation до 8/16 GiB на 5090 перевіряє лише частину memory planner;
воно не імітує bandwidth/compute/driver поведінку реальної карти цього класу.
Qualification matrix має включати справжні 8 і 16 GiB конфігурації, а також
shared-memory notebook; до перевірки рекомендації мають статус estimated.
Безпосередньо перед load повторно перевірити доступний memory budget.

**Уточнення користувача:** 8 GiB laptop GPU — пріоритетний масовий сценарій.
Користувач має для майбутніх тестів ноутбук з RTX 3080 16 ГБ; це доступний
кандидат qualification hardware, ще не перевірений нами. Перед запуском
зафіксувати ОС, driver, GPU identity/фактичну VRAM, RAM, TGP/power mode й thermal
state. Порівняти cold/warm та sustained runs від мережі з однаковими задачами.
Кваліфікація 3080 16 ГБ не замінює реального 8 ГБ ноутбука. Адреса/доступ та
вільний час пристрою мають бути визначені до експериментів; надання цієї
інформації про обладнання саме по собі не запускає тест.

### Алгоритм вибору

1. Відсіяти несумісні model/backend/device combinations.
2. Побудувати плани розміщення ваг, activation buffers і KV з резервом пам'яті.
3. Відсіяти варіанти, що порушують політику якості або потрібні tool surfaces.
4. На вільному пристрої виміряти cold/warm TTFT, prefill, decode, task throughput,
   peak memory та, якщо є достовірні counters, energy. Врахувати copies/sync і
   тривалу роботу після прогрівання, а не лише короткий burst.
5. Обрати профіль: «Швидкість», «Тихо/батарея», «Мінімум пам'яті» або Auto.
   Політика якості задається окремо; економія батареї не дозволяє приховані втрати.
6. Зберегти recipe за model/engine/driver/hardware/quality/power identities.
   Зміна значущих компонентів робить попередню кваліфікацію неактуальною.

Ділити graph довільно між NPU/GPU не плануємо: використовуємо підтримані
provider-ом розбиття або окремо кваліфіковані межі. KV має залишатися сумісним
між prefill і decode. Надлишкові передачі можуть перекрити виграш прискорювача.
Непідтриманий NPU план пояснюється в UI; fallback не змінює модель чи precision
без згоди. Автокалібрування не запускається під час активної роботи користувача.

### Автоматичні бенчмарки за вибором користувача

На картці моделі є дія **«Підібрати найкращі налаштування для мого комп'ютера»**.
Це окремий відновлюваний job. Перед запуском користувач бачить кількість
кандидатів, оцінку часу/тимчасового диска та вибирає сценарій: діалог, довгий
контекст, coding agent або паралельні запити. Контекст і кількість одночасних
запитів є умовами задачі: менше вікно не може непомітно виграти порівняння.

Два режими пошуку:

- **Швидкий:** обмежений бюджет часу, попередній відбір і детальна перевірка
  найкращих кандидатів. Звіт явно показує неперевірені комбінації.
- **Повний:** усі сумісні комбінації в оголошеній скінченній матриці параметрів,
  із pause/resume. Перебір може тривати довго; до запуску показуємо оцінку.
  Досягнення ліміту часу залишає результат частковим, а не «все перевірено».

Матриця включає backend/device, CPU threads, offload, розміщення й місткість
кешів, compression recipe/block size, device decode, batch/microbatch та
speculation там, де їх підтримують модель і engine. KV quantization, V-only та
інші lossy варіанти потрапляють в окремий явно дозволений експериментальний
набір. Вхідна модель, tokenizer, задача й політика якості зафіксовані;
порівняння іншої квантизації моделі показується окремо.

Порядок виконання:

1. Зафіксувати модель/digest, software/hardware identities, живлення, параметри
   сценарію та визначений baseline. Відсіяти несумісні або небезпечні для
   memory budget кандидати із поясненням.
2. Перевірити output/tensor parity для non-lossy змін; для lossy — окремі
   quality gates charter. Невдалий або незавершений прогін не може перемогти
   завдяки меншій кількості токенів.
3. Виконати парні повтори baseline/candidate з однаковим workload, sampling
   policy та cold/warm cache умовами; чергувати порядок для зменшення thermal
   drift. За шумного стороннього навантаження позначити результат забрудненим.
4. Для фіналістів повторити незалежні перевірочні задачі, які не використовувалися
   для підбору; не перетворювати tuning score на доказ збереження якості.
5. Надати таблицю: quality status, TTFT, prefill/decode, input/output/reused
   tokens, час завершеної задачі, RAM/VRAM, доступні energy дані, кількість
   повторів і діапазон невизначеності. Для agent workload окремо рахувати
   model requests, tool calls та очікування інструментів/компіляції.
6. Рекомендувати найкращий перевірений профіль для вибраного сценарію. Якщо
   різниця в межах шуму, не оголошувати прискорення; залишити baseline або
   запропонувати еквівалентний дешевший за пам'яттю/енергією варіант. Для заяв
   про малі прирости дотримуватися повторів і статистики charter.

Глобального «найшвидшого для всіх задач» профілю не обіцяємо. Зберігаємо recipe
разом із workload fingerprint, покриттям пошуку, quality evidence та версіями.
Користувач може застосувати переможця, залишити попередній профіль або окремо
вибрати «застосувати найкращий після завершення» перед запуском job.
Автоматичне застосування проходить звичайну switch transaction із rollback.

Benchmark job отримує exclusive lease на керований worker: активна користувацька
сесія не переривається. Скасування/помилка/OOM завершують лише власний candidate,
зберігають уже отримані результати й відновлюють попередній профіль за можливості;
помилка відновлення показується явно. Нові engine/driver/model versions позначають
результат як застарілий і пропонують повторити перевірку. Приватні задачі
користувача використовуються лише за його вибором; стандартний набір — локальний,
версійований і без передачі prompts назовні. Поточне випробування користувача
не є дозволом запускати цей підбір зараз.

## 4. Що переноситься на інші моделі

Наявний engine спеціалізований під `qwen4exp`; це видно в
`engine/strata/src/program/generate.cpp`, model geometry та CUDA kernels.
Загальний формат tensors не робить execution graph універсальним.
Підтримка нової моделі має три окремі рівні: **прочитати → коректно виконати →
виконати з конкретною оптимізацією**.

| Підхід | Залежність від моделі | Необхідна адаптація |
| --- | --- | --- |
| Download, manifests, resume, lifecycle, telemetry | низька | формат, metadata, ліцензія |
| Блокове lossless-стиснення ваг | принцип загальний | codec, tensor layout, entropy; виграш не гарантований |
| Стиснені ваги на GPU, decode потрібного блока | загальна ідея | decoder для пристрою, integration із matmul, memory scheduling |
| KAR progressive/lossy представлення | tensor codec можна адаптувати | діапазони/геометрія tensors, allocation точності, quality gate кожної моделі |
| Поточний KAR PLE row cache | висока | потрібна відповідна PLE lookup table; у моделі без PLE ця оптимізація відсутня |
| Кеш активних експертів | MoE | router, expert layout, activation distribution; dense-модель не має такого router |
| KV paging/reuse/quantization | середня/висока | attention layout, позиції, state identity; квантований KV має окрему перевірку якості |
| V-only | дуже висока | attention math, norms, RoPE, indexer; можливе навчання/адаптація моделі |
| Speculative decoding | метод загальний | сумісний draft/tokenizer, точний verifier; MTP потребує відповідного шляху моделі |

Отже, **продукт не прив'язуємо до одного Qwen, але не обіцяємо всі трюки кожній
моделі**. Model adapter описує graph, tokenizer, chat template, tool/reasoning
serialization і capabilities. Optimization recipe окремо задає сумісність
із model architecture, quant, backend та hardware і посилається на validation.

Поточний користувацький профіль — KAR для PLE з додатковою втратою точності;
це не доказ повного KAR-resident engine для довільної моделі.
[Реальний GPU PLE експеримент](experiments/2026-10-03-agent-gpu-kar-threejs.md).
V-only retrofit нашої Qwen не пройшов агентну перевірку якості, хоча kernel
тести пройшли. Це не заборона методу для інших моделей і не підстава вмикати
його для них автоматично.
[Звіт V-only](experiments/2026-10-04-keyless-runtime.md).

Перенесення decoder на Metal є окремою kernel-роботою. Для NPU довільний CUDA
decoder непридатний: потрібний підтриманий graph/operator або інше представлення.
Розпакування на CPU перед NPU може економити диск, але не дає автоматично
compressed residency чи меншого device traffic. Розрізняємо ці можливості в UI.

## 5. Модель, стиснення та збереження якості

Durable pipeline:

```text
resolve pinned source → download/resume → verify → inspect
→ estimate temporary disk/RAM → prepare candidate → validate
→ measure eligible plan → atomically publish artifact → load
```

SQLite WAL зберігає registry, jobs, checkpoints і recipes; service — один writer.
Ваги зберігаються immutable файлами поза DB. Manifest містить source revision,
digests, tokenizer/template, tensor representation, encoder/engine versions,
точність, dependencies (включно з correction layer), результати перевірок.
Після аварії продовжуємо з перевіреного checkpoint; незавершений artifact не
стає доступним для serving. Cancel прибирає лише job-owned temporary files.

Типова політика — **без додаткових втрат відносно вибраної вхідної моделі**.
IQ3/IQ4 уже квантовані: точне відновлення їхніх bytes не повертає FP16 оригінал.
Lossless recipe визначає, що саме відновлюється точно: bytes quantized blocks
або canonical tensor values. Correction layer мусить забезпечити цей контракт;
його розмір може прибрати всю користь стискання. Інші kernels можуть мати
відмінне FP округлення навіть із точними вагами: числові tolerances та greedy
output порівнюємо з визначеним baseline.

Lossy recipes позначаються явно й мають незалежні perplexity, retrieval,
tool-call та task-completion gates за charter. Вдалий короткий діалог не є
quality gate. Наявний свідомо вибраний користувачем experimental profile не
переписує цю політику типових налаштувань.

Окремі capability flags:

- `compressed_storage`: економія диска;
- `compressed_transfer`: передавання стиснених blocks;
- `compressed_residency`: blocks залишаються стисненими на device;
- `decode_on_device`: decoder виконується на device;
- `fused_decode_compute`: computation споживає blocks без повної materialization.

Жоден flag не випливає автоматично з попереднього. Якщо стискання не допомогло,
зберігаємо придатний вихідний варіант і показуємо результат. Після верифікації
повного runnable bundle можна прибрати відтворювані source/intermediate copies
відповідно до політики користувача; не видаляємо потрібні correction dependencies.

## 6. Lifecycle, ізоляція й безпека

Workers — окремі процеси з versioned handshake і контрактом
`probe/prepare/load/generate/cancel/drain/unload/stats`. Capability negotiation
включає model architectures, quant, context/slots, tools/reasoning/structured
output, compressed flags, ОС і driver constraints. Failure одного worker
не повинен втратити durable registry або лишити незавершений API stream.

Switch transaction: підготувати target → перевірити ресурси й dependencies →
дочекатись завершення активних запитів за вибраною користувачем політикою →
вивантажити керований worker → завантажити target → readiness → опублікувати endpoint.
При невдачі спробувати відновити попередній recipe й явно показати результат.
Сторонні GPU процеси не зупиняти. За невідомої або неповної власності ресурсів
перемикання відмовляє з діагностикою. Наявний switch controller — відправна точка:
[STRA-35](experiments/2026-10-04-model-switch.md).

Model code з репозиторіїв не виконуємо автоматично. Download/extraction обмежують
розмір і paths; engine packages мають pinned versions і перевірені підписи.
API типово loopback з authentication; management доступний власнику через IPC.
Remote — явно налаштований SSH/TLS endpoint. Credentials: Keychain, Windows
credential storage, Linux Secret Service; для headless — захищений локальний
secret file як явна альтернатива. Логи й telemetry без prompts/secrets за замовчуванням.

## 7. Доставка та CI/CD

Один встановлений продукт із CLI; пакети окремі для ОС/architecture.
Немає одного executable, спільного для Windows/macOS/Linux. Rust control plane
залишається без Python у production serving. Native preparation — ціль продукту;
offline Python experiments не стають прихованою runtime dependency.
Engine packs завантажуються за потреби; драйвери ОС/GPU не вшиваємо.

macOS: signed/notarized app і CLI; Windows: signed installer/пакет та CLI;
Linux: CLI archive спочатку, desktop package далі. Background service per-user:
launch agent, Windows user process або systemd user; foreground mode не
потребує системного service manager. Updates завантажуються окремо, перевіряються
і застосовуються між сесіями з rollback, без зупинки активної генерації.

CI матриця першого розширення: Linux x86_64, Windows x86_64, macOS arm64.
Інші CPU architectures і мінімальні версії ОС — після кваліфікації dependencies.
На всіх ОС: Rust checks, IPC/API contract fixtures, fake-worker crash/reconnect,
job recovery, installer/CLI smokes, path/permission checks. На реальному залізі:
NVIDIA Linux, Metal Mac, Windows CPU/GPU і окремі Intel/AMD NPU SKU. Для NPU
перевіряємо фактичний execution placement, не лише успішне відкриття provider.
Приватні weights і captures не потрапляють у Git або публічні CI artifacts.

Linux workflow уже є в репозиторії; hosted GitHub Actions run та видачу signed
desktop packages цей документ не підтверджує. Сертифікати, signing і release
infrastructure — окремі delivery dependencies.

## 8. Послідовність реалізації

1. **Спільний контракт і CLI:** винести registry/jobs/capabilities/lifecycle із
   поточної Linux реалізації. Gate: existing Responses/harness поведінка збережена,
   recovery та explicit unsupported responses перевірені.
2. **Mac UI + remote/local:** native shell керує перевіреним Linux endpoint;
   додати local Metal worker і одну реально перевірену невелику модель іншої
   архітектури. Gate: самостійна агентна задача, tools, cancellation, memory bounds.
3. **Офісний NPU ноутбук:** один конкретний AMD або Intel SKU, одна підтримана
   модель; CPU/iGPU/NPU/hybrid порівняння якості, швидкості й енергії. Gate:
   відомий execution placement і збереження якості; потім розширення matrix.
4. **Windows UI та Linux UI:** підключити до того самого контракту, package/update
   recovery й OS integration. Linux CLI залишається повноцінним server продуктом.
5. **Автоматичні compression recipes:** спочатку точне відновлення + чесні
   memory/speed результати; потім Metal/device decoders, інші tensors/архітектури
   та явно експериментальні lossy recipes з окремими gates.

UI, engine portability і нові model optimizations мають окремі implementation
задачі. Цей етап завершується дизайном; він не запускає нові експерименти й не
змінює активну сесію користувача.

## Remote inference через SSH — STRA-50

Ціль виконання є явною: `Local` або `Remote`. Вибір remote зберігає той самий
сценарій «модель → підготовка → запуск», але ресурси, модельні файли та jobs
належать серверу. Ноутбук зберігає налаштування підключення, UI й локальний endpoint.
Параметри SSH: host/alias, port, user, посилання на ключ або системний SSH agent.
Приватні ключі й паролі не зберігаються у профілі/логах/репозиторії.

Послідовність майстра:

1. Перевірка SSH і host identity. Невідомий ключ показується користувачу для
   довіри; змінений ключ зупиняє підключення. Перевірка host key не вимикається.
2. Read-only preflight сервера: ОС, архітектура, CPU ISA, RAM/VRAM, драйвер,
   прискорювачі, доступне місце. План використовує серверні ресурси.
3. Підбір сумісного перевіреного runtime-артефакта. Встановлення у власну
   користувацьку теку через staging і атомарну активацію, без автоматичного sudo
   або заміни драйвера. Manifest фіксує версію, digest, capabilities та ownership.
4. Завантаження моделі прямо на сервер; підготовка/стискання та quality gate
   згідно політики. Можна імпортувати вже наявний файл без повторної передачі.
5. Запуск керованого worker на серверному loopback. Заміна активної моделі
   відбувається лише через явну дію перемикання, з перевіркою запитів і rollback.
6. Власний SSH-тунель до `127.0.0.1:<local-port>`. Перевірка зайнятого порту;
   endpoint для harness показується лише після готовності моделі й тунелю.

Стани `disconnected → verifying → inspecting → preparing → starting → ready`
доповнюються `reconnecting`, `failed`, `stopping`. UI окремо показує SSH,
підготовку моделі та inference readiness. Зникнення тунелю не означає аварії
worker. Після sleep/network interruption відновлюємо transport і читаємо стан;
частково виданий inference-запит автоматично не повторюємо. Закриття UI,
зупинка тунелю та зупинка remote runtime — різні дії. Зупиняємо лише власний
процес з перевіреним instance id/PID/start time, не стороннє GPU навантаження.

Перший remote worker target — Linux. Mac/Windows/Linux є клієнтами; підтримка
remote worker на інших ОС додається за фактичною підтримкою engine, не лише UI.
Автопідбір зберігає серверний hardware/driver fingerprint, конфігурацію моделі,
cache state й network latency окремо від decode/prefill.

Реалізація декомпозована в MCP: STRA-51 (профіль/preflight), STRA-52
(provisioning), STRA-53 (tunnel/UI). На цьому етапі це специфікація; готового
SSH deployment у новому desktop ще немає. Інтеграційний gate — окремий чистий
Linux host: install/resume/rollback, Responses tool calls через тунель,
перепідключення й cancellation. Поточний користувацький сервер не є стендом
для руйнівних перевірок.

## Пул локальних і SSH-вузлів — STRA-54

Користувач може додати **кілька** цілей виконання одночасно. Local/Remote —
властивість вузла, а не глобальний перемикач застосунку. Один Rust gateway на
ноутбуці представляє їх harness як каталог моделей і явно налаштовані пули.
Це desktop-сценарій горизонтального масштабування з G9/M6 charter.

```mermaid
flowchart LR
    H[Harness: паралельні запити] --> G[Локальний Responses gateway]
    G --> Q[Планувальник: модель, capabilities, вільні слоти]
    Q --> L[Mac: локальна модель]
    Q --> T1[SSH tunnel A]
    Q --> T2[SSH tunnel B]
    T1 --> A[Сервер A: модель і власний KV state]
    T2 --> B[Сервер B: модель і власний KV state]
```

### Контракт і вибір моделі

- `Node`: стабільний id, local/SSH transport, hardware fingerprint, ownership,
  trust scope, окремі connection/readiness стани й доступні ресурси.
- `Deployment`: node id, модель/digest, quantization/recipe, quality status,
  engine version, capabilities, max context, слоти й resource group.
- `Pool`: явний список deployments і правила маршрутизації. Точний model id
  направляється тільки до відповідного deployment або еквівалентних replicas.
  Пул різних моделей вмикається явно, з дозволеними задачами, capabilities,
  quality/privacy constraints; вибір конкретної моделі не підміняється мовчки.
- Gateway надає `/v1/models` з доступними model/deployment IDs та pool aliases,
  `/v1/responses` для виконання і окремий management API для стану пулу.
  Відповідь/метрики зберігають фактично вибрану модель, вузол та recipe.
  Віддалений вузол отримує дані лише для призначеного йому запиту; telemetry
  за замовчуванням не містить prompts, коду або секретів.

### Паралельність і стан

Один вільний сумісний слот на кожному з трьох незалежних вузлів дозволяє
виконати три незалежні запити одночасно. Harness має сам надсилати їх
паралельно; gateway не розбиває послідовну агентну задачу автоматично.
Наявність трьох моделей у каталозі не означає три вільні слоти: перевіряємо
фактичну готовність, RAM/VRAM і спільні GPU resource groups. Два SSH aliases
до одного worker не подвоюють його місткість.

Admission атомарно резервує слот і memory budget. Далі кожен запит має власні
stream, cancellation, usage і terminal state; загального inference lock немає.
Усі terminal/error/cancel шляхи звільняють reservation. Черга обмежена й
справедлива, з timeout/backpressure. Метрики розділяють queue, network, prefill,
decode та end-to-end час; додавання вузлів не є гарантією трикратного прискорення.

Conversation/`previous_response_id` прив'язується до власника стану, моделі та
версії. Окремі незалежні сесії можна розподіляти; продовження сесії не мігрує
мовчки. За втрати її вузла gateway повертає визначену помилку або пропонує явне
відновлення з повної історії, коли воно підтримане. Перерваний SSE і неоднозначну
відправку автоматично не повторюємо без worker-side deduplication. Втрата одного
вузла не скасовує запити на інших. SSH reconnect і retries не можуть повторити
tool calls або створити другий terminal event.

### UI та gate

Розділ «Комп'ютери» містить кілька локальних/remote вузлів. Картки показують
модель, слоти, запити, чергу, ресурси, tunnel/readiness та помилки. Редактор пулу
дозволяє включити вузли, вибрати дозволені моделі й routing policy; endpoint
для harness залишається один. GUI і gateway мають незалежний lifecycle.

MCP: STRA-55 — registry/deployments/pools; STRA-56 — scheduler/admission/stream
isolation; STRA-57 — UI і інтеграційний gate. Автотести з fake workers доводять
маршрутизацію, races, overload, cancellation і failure isolation. Приймання на
реальному local + 2 SSH стенді вимагає трьох перекритих у часі harness-запитів,
коректних незалежних tool calls/terminal events, фактичного model attribution
та виміряної concurrency. Цей розділ фіксує дизайн; pool gateway ще не реалізований.

**Оновлення реалізації:** експериментальний Rust gateway і bounded queue вже є
у `desktop-core` (STRA-56); три паралельні fake workers та черга перевірені через
реальний loopback HTTP. Це ще не інтеграція з GUI/керованими SSH agents і не
real-model gate. Контракт і поточні обмеження: [POOL.md](../desktop-core/POOL.md).

## Постійний node agent і gRPC — STRA-58/59

Рішення користувача: невеликий Rust agent працює на локальному комп'ютері та
кожному віддаленому сервері й керує власними workers/jobs через однаковий API.
SSH потрібний для першого віддаленого встановлення, перевірки
ідентичності й тунелю. Після bootstrap основний management transport —
версійований gRPC канал між локальним Rust service та node agent. Harness
продовжує використовувати локальний Responses HTTP/SSE endpoint.

Один логічний канал на вузол містить окремі RPC-потоки:

- handshake/version/capabilities та snapshot;
- типізовані команди lifecycle/job/admission/cancel і acknowledgement;
- підписку на state/job events і числові метрики;
- окремий потік inference для кожного запиту, з власним backpressure.

Повідомлення різних запитів не складаються в одну необмежену чергу. Окремі
HTTP/2 streams і bounded application queues запобігають блокуванню control
великим потоком метрик; низькопріоритетні метрики можна об'єднувати до останнього
значення. Загальні transport limits і bandwidth залишаються спільними.
gRPC має transport flow control, але політику черг визначає застосунок.
[gRPC flow control](https://grpc.io/docs/guides/flow-control/).

Відновлення після обриву:

1. Клієнт позначає вузол disconnected і тимчасово припиняє новий admission.
   Сам disconnect спостерігача не звільняє зайняті слоти на сервері.
2. Відновлює tunnel/channel з exponential backoff, jitter та узгодженим
   keepalive; reconnect до інших вузлів незалежний. Auth/schema mismatch
   має окремий стан, не нескінченний швидкий retry.
3. Передає `agent_epoch` і останній застосований `event_seq`. Сервер віддає
   збережені події; за gap/нового epoch клієнт отримує узгоджений snapshot
   із cursor, потім нові події. UI дедуплікує вже застосовані sequence numbers.
4. Команди мають `operation_id`, digest параметрів і збережений стан виконання.
   Повтор тієї самої команди повертає її результат, інші параметри з тим самим
   id відхиляються. Після втрати ack спочатку звіряється статус операції.
   Для рестарту агента потрібний стійкий журнал/reconciliation процесів;
   один gRPC retry не гарантує exactly-once execution.
5. Inference із неоднозначним прийманням або вже виданими токенами автоматично
   не запускається заново. Resume потоку дозволяється лише за окремого
   bounded replay-контракту; інакше повертається явний interrupted стан.

Автоматичні gRPC retries не замінюють application-level reconciliation,
а keepalive лише виявляє transport failure, не доводить готовність моделі.
[gRPC retry](https://grpc.io/docs/guides/retry/),
[gRPC keepalive](https://grpc.io/docs/guides/keepalive/).

Локальний transport — gRPC на loopback; віддалений — такий самий gRPC через SSH.
Обидва потребують per-install автентифікації та захищеного зберігання/отримання
credential; localhost не є винятком для auth. Прямий network gRPC потребує mTLS
і явного enrollment. Local та remote проходять однаковий contract suite:
capabilities, lifecycle/jobs, inference/tool calls/terminal events, cancel ack,
bounded queues, reconnect та reconciliation. Закриття локального UI саме по
собі не зупиняє worker чи запит; явна зупинка — окрема команда lifecycle.
Agent має перелік дозволених команд; RPC «виконай довільний shell» відсутній.
Ваги завантажуються сервером або окремим bounded transfer, не event bus.
UI можна закрити, не зупиняючи remote agent чи inference за замовчуванням.

MCP: STRA-58 — agent/protobuf/control/event service; STRA-59 — reconnect,
resume і reconciliation клієнта. STRA-52/53 використовують цей контракт для
provisioning/tunnel. Початковий gRPC node реалізований локально: handshake/auth,
inventory/planner, snapshot subscription та Responses adapter; див.
[GRPC.md](../desktop-core/GRPC.md). Durable lifecycle/jobs та автоматичне
відновлення ще не завершені. На користувацькому сервері node не встановлено.
