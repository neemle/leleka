# V-only QSA: реалізація та перевірка на RTX 5090

**Рішення:** залишити V-only експериментальним. Kernel і фізичний кеш
пройшли технічні тести. Конверсія наявної Qwen не пройшла перевірку якості
агентної роботи; багатоденний робочий запуск не дозволений цим результатом.
Ціль прискорення інференсу без втрати якості не досягнута.

## Практична задача через console harness

Використано той самий збережений запит: одна HTML-сторінка з хрестиками-нуликами
на Three.js/WebGL, перемогою/нічиєю, Restart, підтримкою телефона та task workflow
у спеціальному LeaseVibe test project. SHA-256 тексту запиту:
`e10a433962e47b191b8269348cf26f9756d070ca800f2fe77213aa13f78023b1`.
Агент отримував завдання через той самий launcher і Responses adapter;
оператор не підказував йому й не виправляв створюваний результат.

| Варіант | Запити моделі / спроби | Виконані tool calls | Згенеровані токени | Середня decode, ток/с | Час агента, с | Результат задачі |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Native K+V, попередній еталон | 49 | 59 | 49 854 | 115,7 | 634,27 | Гра створена, 6/6 незалежних перевірок |
| V-only, лінійна ініціалізація | 1 | 0 | 645 | 85,8 | 16,34 | Переплутав гру з Breakout, файла немає |
| V-only, калібрований query routing | 3 | 0 | 908 | 90,8 | 38,01 | Невідомі/незавершені tool calls, файла немає |

У каліброваному прогоні було одне початкове звернення та два автоматичних retry
harness. Усі три виклики були відхилені до виконання інструмента. Це відрізняється
від звичайного виправлення параметрів після відповіді MCP. У гри немає готового
артефакту, тому її шість браузерних перевірок виконати неможливо.

Decode усереднено як `сумарні output tokens / сумарний decode time`.
908 токенів отримано за 9996 мс decode; швидкості окремих спроб:
86,7, 100,1 і 103,1 ток/с. Input: 67 104, з них reused: 44 726.
Перший prompt мав 22 368 токенів, prefill тривав 25 379 мс; наступні дві спроби
повторно використали 22 363 токени кожна. Токени невдалих відповідей враховано
за журналом engine, оскільки adapter не опублікував їх як завершену відповідь.

Ці невдалі короткі прогони не є зіставним виміром прискорення завершеної задачі:
вони зупинилися перед першою успішною дією. Попередній успішний еталон повторно
не запускався. Його повний опис —
[попередній звіт](2026-10-03-agent-gpu-kar-threejs.md).

## Що реалізовано

- Нативний bounded GGUF → F32 експорт реальних `Wq`, `Wk`, `Wv` та нормалізацій,
  із fingerprint/digest і перевіркою геометрії; повні 83,6 GB шарди повторно
  не хешувалися. Використано вже перевірений manifest.
- Початкове перетворення query у простір V:
  `A = Wk Wv.T pinv(Wv Wv.T)`, `q_keyless = q A`.
- CUDA query routing після наявної Q-нормалізації та перед RoPE. Gate-половина
  вихідного query/gate projection збережена.
- Єдиний INT8 V pool і його scales у resident GPU кеші й host mirror.
  Attention K codes/scales не виділяються та K projection не обчислюється.
- Scores читають позиційно повернутий V; value sum читає вихідний V.
  Друга постійна копія повернутого V не створюється.
- Prefill, decode, speculative verifier, page streaming і snapshots використовують
  це представлення; snapshot формату K+V не відновлюється у V-only.
- Окремі ключі QSA indexer та звичайний K+V кеш MTP draft-моделі збережені.
- M-RoPE scores використовують відповідні time/height/width позиції. Числова
  арифметика цього шляху перевірена; якість задач із зображеннями не кваліфікована.

Метод — експериментальний retrofit з
[Keyless Attention](https://arxiv.org/html/2606.21848v1).
Робота авторів навчає моделі з нуля. Це не доказ, що заміна attention у вже
навченій і квантованій Qwen збереже її якість. Поточний retrofit залишає вихідні
Q-нормалізацію та gate і навчає додаткові routing matrices; він не є відтворенням
усього навчального експерименту авторів.

## Технічні перевірки

| Перевірка | Результат |
| --- | --- |
| CUDA query routing проти незалежного CPU matrix product | max abs `6.55651093e-7` |
| Attention, текстові позиції, 3 causal selections, переставлені сторінки | relative L2 `1.32283452e-7`; max abs `2.78549168e-8` |
| Attention, різні M-RoPE time/height/width позиції | relative L2 `1.32984469e-7`; max abs `2.55048025e-8` |
| Resident проти streamed V-only, 40 000 cells | 306 batches; 717 880 block lookups; 70 200 misses; 0 overflow; 0 failures; побітова рівність outputs |
| V-only ring restore | Outputs побітово ідентичні resident |
| Conversation snapshots, включно з K+V форматами та V-only | 2448 checks passed; немає K payload/pools у V-only |
| Routing identities і numerical gradient калібрування | 5 Python tests passed |
| Rust | 96 tests passed, fmt та Clippy passed |
| Статичний Linux CLI | GGUF/KAR smokes; точний F32/Q2_0 export; відмова overwrite; nonfinite output cleanup — passed |
| Linux CPU engine | 5 CTest tests passed |
| Фінальний CUDA CTest на вільному GPU | 3/3 passed |

Точність CUDA gate: query max abs ≤`2e-6`; attention relative L2 і max abs
≤`1e-5`. Незалежний CPU oracle використовує double accumulation і explicit
RoPE/softmax/raw-V retrieval. Раніша спроба запустити окремий CUDA test context,
коли вся модель займала GPU, отримала OOM; після unload усі тести пройшли.
GPU validation script тепер відмовляється запускати їх на зайнятому GPU.
Це не було падінням inference engine.

## Калібрування та якість

Захоплено ordinary-Qwen teacher activations із двох різних prompt:
2061 prefill positions для навчання й 526 для calibration validation.
Калібрування мінімізує causal attention KL, змінюючи тільки query routing.
Вихідні projections, norms, gate і решта моделі заморожені; кешовані K
не синтезуються. Числову похідну objective перевірено finite difference.

Виконано попередній fit із 128 sampled queries та розширений fit із 1024,
до 512 sampled keys, 200 Adam steps, learning rate 0.003. Validation використано
для порівняння fit, тому це calibration validation, не незалежний фінальний
benchmark якості. Агентна задача не входила до цих навчальних текстів.

У розширеному fit середня по heads відносна L2-похибка attention output
на validation лежить між `0.20433868` і `1.25948095` залежно від шару;
найгірший head — `2.28521657`. Зменшення навчальної помилки не зберегло
поведінку на інших даних. Повний агентний прогін також failed.
Не оголошуємо ні збереження якості, ні неможливість методу взагалі.

## Пам'ять

На один QSA block (4 cells × 2 KV heads):

| Представлення | Bytes |
| --- | ---: |
| INT8 K+V із scales | 4224 |
| INT8 V-only із scales | 2112 |

Для 12 main QSA layers і 256K cells економія K codes/scales становить
1.546875 GiB у повному host mirror. При 32K resident економія resident cache —
198 MiB; routing matrices додають приблизно 72 MiB GPU пам'яті. Indexer та MTP
не входять у ці половини. Збереження половини QSA cache не означає половину
всієї VRAM: expert cache auto використовує доступне місце. Завантажена модель
займала 31 773 MiB GPU, після зупинки — 34 MiB.

## Відтворення та provenance

- GPU RTX 5090, Ryzen 9 9950X3D, 128 GB RAM, Linux.
- NVIDIA driver `595.91.07`, power limit `600 W`;
  nvcc `13.2.86`, CUDA architecture `120`.
- Модель Qwen3.8-Flash-Next GSQ-RCO IQ3_S, source shard identities у
  `manifests/qwen3.8-flash-next-iq3-s.json`; native expert weights, без KAR overlay.
- Конфігурація: один слот, **256K configured context**, INT8 V-only main QSA,
  32K resident, MTP spec 4, expert cache auto. Фактично заповнений prompt —
  22 368 tokens; повний 256K/512K quality gate не пройдено.
- Upstream identity збережено у `docs/upstream.md`; local base — `46a9787`.
- SHA-256 engine саме каліброваного агентного прогону:
  `fdd4ace410d57eff4fe67f33e13fc5f43ed8981b597689a6047b6460e87e4cd9`.
  Після прогону додано defensive buffer guards і restoration guard для MTP;
  фінальна збірка має окремий hash у приватному verification record.
- SHA-256 початкового routing:
  `70d4c7b440f6dddbae755c340a27d8cd2a5e626233729e85fc8ccf1a83db796f`.
- SHA-256 routing каліброваного агентного прогону:
  `5c70306b0d5e0b351f0f3f60561e37e78dff44a5a3ec7628e835cd9adf8e94e0`.
- Лінійний агентний прогін є діагностичним: окремий digest його проміжної
  engine-збірки перед заміною не збережено.
- Сирі captures, logs, credentials, routing weights і generated outputs — тільки
  у приватних ignored/cache шляхах. Стиснені моделі не публікуються.

Встановлено обидві пари назв launcher: `codex-qwen`/`codex-qwen-ctl` та
`qwen-codex`/`qwen-codex-ctl`. Експериментальний opt-in profile:
`strata-next-v-only --kv-mode without-key --layout 1x256 --kv-cache q8_0`.
Profile явно позначено як такий, що не пройшов quality gate.
Після експериментів server зупинено й попередні console connection/config
відновлено. Тимчасові exports, teacher captures і зайві routing/build artifacts
прибрано; перевірені source shards і потрібний фінальний prototype збережено.
Прибрано 1 693 472 325 bytes проміжних файлів (приблизно 1,58 GiB).
