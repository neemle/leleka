# Рукопис Leleka для arXiv

**Leleka: Model Compression and Session Multiplexing for Long-Context Coding Agents on One GPU.**

Англомовний рукопис містить метод, виміри, аналіз якості, пов’язані роботи та додаток із походженням експериментів. У `leleka.tex` вбудовано бібліографію. Для компіляції достатньо стандартних пакетів LaTeX.

## Що саме додає Leleka

- **KAR.** Вкладене кодування походить із Koference. Han та співавтори вже квантують ту саму n-грамну таблицю Qwen3.8-Flash-Next до 13,4 ГБ за двобітного коду й відновлюють лише вибрані рядки. Внесок Leleka — шлях від конверсії GGUF з обмеженою пам’яттю до обслуговування з розрідженого `memfd`. Він зберігає вихідні офсети архіву та перевіряє хеш списку діапазонів і їхніх байтів. Виміряні 36,6 ГіБ стосуються повної та розрідженої копій **того самого** KAR. [N-Gram Memories at Two Bits](https://arxiv.org/abs/2610.21810v3), [SlackTier](https://arxiv.org/abs/2611.13413), реалізація розрідженого завантаження: spec node `kar-sparse-memfd.md`.
- **Мультиплексування.** Strata вже паркує сесії в RAM і дозволяє запозичити чекпойнт, SGLang уже вирівнює певні рекурентні чекпойнти за сіткою, а Marconi та HiState оцінюють вартість рекомп’ютації та пам’яті. Внесок Leleka — конкретний спосіб відновлення одного слота Qwen: спільні блоки K/V та індексу, узгоджені стани GDN, історії PLE і MTP, імпорт лише відсутніх блоків та оцінка витіснення за приростом повторної обробки відносно найближчого вцілілого предка на байт, який справді вивільниться. 5-кратна різниця p95 TTFT виміряна проти контрольного режиму з однією активною історією. [Strata](https://github.com/Niko1221/Strata/blob/41cf05a06a25dd29103b7b27a2279a3f60c21876/docs/DETAILS.md), [SGLang](https://github.com/sgl-project/sglang/blob/99e4233f633a9835987308e6f0a7fb262fc34d62/python/sglang/srt/managers/schedule_policy.py), [Marconi](https://arxiv.org/abs/2411.19379), [HiState](https://arxiv.org/abs/2610.41508), заміри Leleka: spec node `prefix-cache.md`.

## Джерела результатів

| Твердження | Запис і прив’язка до історії |
| --- | --- |
| Архів KAR level 2 займає 55,296 ГБ проти 83,618 ГБ вихідних GGUF. Розмір і відносну похибку також виміряли для рівнів 2 і 3 на двох вибраних зрізах. | Перевірка повної конверсії та зрізів: spec node `build-validation.md`. Техніка вкладених бітових площин походить із Koference, ревізія `806d2398`. Походження декодера зафіксовано в [GPU KAR](../gpu/kar/README.md). |
| Таблиця PLE займає 16,0 ГБ проти 28,8 ГБ. У парному replay prefill становить 4 206 проти 3 741 токенів/с. Різниця у швидкості decode невизначена, зміна логітів вимірювана. | `740d84113`, `5cc2257ea`. Парні заміри KAR і GGUF: spec node `experiments/kar-off-ab-5090.md`; швидкість: spec node `e2e-data/kar-off-ab/speed/speed.md`; числова якість: spec node `e2e-data/kar-off-ab/quality-a-kar-vs-gguf.txt`. |
| Розріджений `memfd` вивільняє 36,6 ГіБ проти повної копії того самого KAR. Записані top-16 log-probabilities і draft traces збігаються побітно. | `4c1b10e2b`, `2a23976c5`, `0111c3dc6`. Перелік діапазонів: spec node `kar-sparse-memfd.md`; релізні результати Q12 та A6: spec node `release/5090-v0.1-checklist.md`. |
| У синтетичній трасі чотирьох сесій p95 TTFT зменшується з 27,6 до 5,5 с. Для двох сесій із приблизно 180k токенів TTFT повернення становить 2,72–4,76 с, імпорт стану — 175–194 мс. | `8ad4dd5d7`, `d53db650f`, `25538a830`, `44e57ee30`. Контроль — режим одного активного стану в тестовому рушії. Префіксний кеш, розділ Results: spec node `prefix-cache.md`. |
| Живий Codex із трьома сесіями здійснив 48 перемикань, медіана імпорту 29 мс. Максимум черги 51 с. | `7d580590d`, `b54e334a8`. Звіт живого запуску: spec node `experiments/orchestrator-subagents-smoke.md`. |

Усі наведені GPU-результати взято з історії репозиторію. Числові висновки в рукописі розрізняють розмір файлів, резидентну пам’ять, швидкість prefill, TTFT і час завершення задачі. Порівняння з іншими реалізаціями кешування подано в огляді літератури. Натхнення Leleka та атрибуція рядків, які досі буквально належать Strata, описані в [UPSTREAM.md](../third_party/strata/UPSTREAM.md).

## Збірка й подання

Команди для TeX Live з кореня репозиторію.

```powershell
New-Item -ItemType Directory -Force dist/leleka-arxiv | Out-Null
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=dist/leleka-arxiv paper/leleka.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=dist/leleka-arxiv paper/leleka.tex
tar.exe -czf dist/leleka-arxiv/leleka-source.tar.gz -C paper leleka.tex
```

Робоча основна категорія `cs.DC`. Ім’я **Pavlo Ratushnyi** взято з історії Git. Перед поданням узгодьте список авторів, афіліації й контакт, а також посилання на матеріали, які можна відкрити читачам. Пакет вихідного коду містить лише `leleka.tex`. [Вимоги arXiv до TeX](https://info.arxiv.org/help/submit_tex.html), [інструкції з подання](https://info.arxiv.org/help/submit/index.html).
