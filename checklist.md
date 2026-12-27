# libgsp plotting: checklist

زمینه و دلیل هر تصمیم در `handoff.md` است. `[x]` یعنی انجام و (در حد گفته‌شده) تست شده؛ `[ ]` یعنی هنوز انجام نشده.

---

## انجام‌شده

- [x] فاز ۱ کامل پیاده و تست شد (۴۷ تست جدید؛ کل مجموعه ۲۲۲/۲۲۲ پاس؛ ۴۲ تست plotting زیر ThreadSanitizer بدون هشدار؛ سرور با `sample03` دستی تست شد)
- [x] بخش بدون‌سرورِ فاز ۲: `saveHtml`/`save`/`saveDir`/`saveSvg`، assetهای Linked/Inline، تم، ایزولاسیون Iframe

- [x] کلون `libgsp`، `httpp` (`MohammadRaziei/httpp`) و `novasvg` (فعلاً لازم نیست)؛ کلون اشتباهی `daedric/httpp` پاک شد
- [x] خواندن کد plotting فعلی (`Figure`، `FigureManager`، `Axis`، `GraphSvg`) و دو مثال three.js
- [x] طراحی لایه‌ها، مکانیزم‌های توسعه‌پذیری، دو pipeline، تقسیم targetها
- [x] دیاگرام کلاس v3 (با پارسر Mermaid اعتبارسنجی شد)
- [x] کپی و تنظیم `EmbedFile.cmake`، `embedded_files.in.hpp`، `CopyRuntimeDlls.cmake` برای libgsp
- [x] patch ساخته و با `git apply --check` روی کلون تمیز تأیید شد
- [x] تست `EmbedFile` با GCC: بایت‌ها یکسان (فشرده و خام، باینری، فایل خالی)، بیلد reproducible، حالت string-literal، `COMPRESS=OFF`، fallback برای CMake قدیمی

---

## فاز ۰: زیرساخت بیلد

- [x] `git apply libgsp-cmake-embedfile.patch` و commit — قبلاً commit شده بود (`6120dc3`)
- [ ] تصمیم `cmake_minimum_required`: ۳.۱۸ (فشرده‌سازی `EmbedFile`) یا ۳.۲۱ (اگر httpp وابستگی شود)
- [ ] تست `EmbedFile.cmake` روی **MSVC**، **ویندوز**، **macOS** (در CI)
- [ ] تست `gsp_copy_runtime_dlls` روی ویندوز با `BUILD_SHARED_LIBS=ON`
- [ ] (اختیاری) `GSP_ARCH_NATIVE` و `GSP_FAST_MATH` در `Optimize.cmake` پیش‌فرض OFF
- [ ] گذاشتن `three.module.min.js` در `src/assets/` (نسخه‌ی قفل‌شده؛ مثال‌ها `0.173.0` استفاده می‌کنند)
- [ ] وصل کردن `embed_files(... COMPRESS)` به `CMakeLists.txt` و اندازه‌گیری حجم باینری و زمان کامپایل با فایل **واقعی** (عدد تستی خوش‌بینانه بود)
- [ ] تصمیم: قالب‌ها (`EmbedTemplate`) هم به `EmbedFile` بروند؟

## فاز ۱: هسته‌ی مدل (بدون HTTP)

- [x] `Bounds`، `Primitive` (Point، Segment، Stem، Text، Custom)، `Fragment`، `Asset` (با `is_gzip`)، `RenderContext`، `RendererCaps`
- [x] `Plot` با NVI: `bounds()` غیر virtual و cache‌شده؛ `computeBounds()` و `computePrimitives()` protected؛ `version()`؛ `renderFor(viewKey)` اختیاری
- [x] `AxisSpec` و `Dim` (label، limits خودکار/ثابت، ticks، scale)
- [x] `Axis`: لیست `shared_ptr<Plot>` (hold on)، `setView(key)` رشته‌ای، `clear()`، `hold(bool)`
- [x] `RawHtmlPlot` و حفظ `Axis::setBodyHtml` (سازگاری عقب‌رو)
- [x] `PlotRegistry`، `ViewRegistry`، `AssetRegistry`
- [x] `GraphPlot` (`BaseGraph` + `Signal`) و `Svg2DRenderer` روی `GraphSvg` — انحراف از طرح: `GraphPlot` فقط Primitive تولید می‌کند و `Svg2DRenderer` آن‌ها را مستقیم می‌کشد؛ `GraphSvg` استفاده نشد (چون چند لایه باید در یک دستگاه مختصات بنشینند)
- [x] `FigureManager`: `figure(title)` → `shared_ptr<Figure>`؛ قفل برای دسترسی هم‌زمان؛ حذف رفتار کپی در `addFigure`
- [x] `Figure::render()`: جمع کردن `Fragment`ها و یکتا کردن assetها با `key`
- [x] `RenderPipeline` و `RenderMiddleware` به شکل پیازی `(Fragment, ctx, Next)`
- [x] تست‌ها: union شدن bounds، لایه‌ها در hold on، یکتا شدن asset، ترتیب middleware، سازگاری `RawHtmlPlot`، primitive ناشناخته با `RendererCaps` (هشدار/skip، نه crash)
- [x] `sample03_plotting.cpp` با API جدید هم‌چنان کار کند

## فاز ۲: بک‌اند مرورگر و ذخیره

- [ ] استخراج `gsp.js` از `hybrid-example.html` و `threejs-example.html`: `GspView.mount(rootEl, data)`، بدون id سراسری، تولتیپ مشترک
- [ ] `Three3DRenderer` و `HybridRenderer` (داده در SVG، ۳ بعدی از روی آن)
- [x] CSS اسکوپ‌شده و `setIsolation(Iframe)` — مسیر Shadow DOM منتظر `gsp.js` است (فعلاً به Module برمی‌گردد و هشدار می‌دهد)
- [x] تم با `data-theme` و متغیرهای CSS (برای `svg2d`) — رویداد `themechange` برای JS هنوز باقی است
- [ ] mount تنبل (`IntersectionObserver`) و `dispose` برای محدودیت WebGL context
- [x] `AssetMode::Linked` و `Inline`؛ تصمیم برای بایت‌های خام در `Inline` (نسخه‌ی غیر فشرده یا `DecompressionStream`) — Linked/Inline کار می‌کند؛ بایت gzip را inline نمی‌کند و به Linked برمی‌گردد (تصمیم `DecompressionStream` هنوز باز است)
- [x] `Figure::saveHtml`، `FigureManager::save`، `saveDir`، `Axis::saveSvg`
- [ ] تست: دو Axis در یک صفحه بدون تداخل id/CSS (✔ انجام شد، `Svg2D.TwoAxesDoNotShareIdsOrCss`)؛ بیش از ۱۶ Axis سه‌بعدی؛ فایل saveشده در مرورگر واقعی باز شود (فقط محتوا بررسی شد، مرورگر نبود)

## فاز ۳: target سرور (`libgsp::serve`)

- [ ] تصمیم `LIBGSP_WITH_SERVER` (پیشنهاد: ON، اختیاری)
- [ ] `FetchContent` برای httpp: commit قفل‌شده، `EXCLUDE_FROM_ALL`، `HTTPP_BUILD_CLI=OFF`، `HTTPP_BUILD_SHARED_LIBS=OFF` برای wheel، `CMAKE_POSITION_INDEPENDENT_CODE=ON`
- [ ] یک پروژه‌ی تستی کوچک با `FETCHCONTENT_SOURCE_DIR_HTTPP` و اندازه‌گیری زمان configure/build (هنوز انجام نشده)
- [ ] **تطبیق نام API ها با کد واقعی httpp** (`route_ws`، `stopper()`، `listen_after_bind()`، `bind_to_any_port`): فقط از README برداشت شده، اجرا نشده
- [ ] `FigureServer` و `ServerHandle` (`url()`، `port()`، `stop()`، `wait()`)
- [ ] routeها: `/`، `/figure/{id}`، `/assets/{name}` (با `Content-Encoding: gzip` وقتی `is_gzip`)، `/figure/{id}/axis/{k}.svg` و `.json`
- [ ] پیش‌فرض bind روی `127.0.0.1` ✔ (روی سرور فعلی cpp-httplib انجام شد) + middleware ی `trusted_host`؛ حذف گارد `#ifdef __linux__`
- [ ] `LiveChannel` روی `route_ws`: `Axis::invalidate()` → push `{axis, version}`؛ رویداد کلاینت → `Axis::on(...)` — بخش برنامه به مرورگر انجام شد (`FigureServer`)؛ رویداد کلاینت هنوز مانده
- [ ] بررسی middleware ی httpp: exception داخل `after` hook، جای state هر درخواست، `forwarded_headers` خارج از `use()`
- [ ] تست‌ها: `listenAsync` و `stop`، پورت خودکار، رد شدن `Host` نامعتبر، آپدیت زنده بعد از `invalidate`

## فاز ۴: توسعه‌پذیری و بایندینگ

- [ ] مثال مستند برای `UserPlot` و `UserRenderer`
- [ ] ثبت `SvgPlot`، `GraphPlot` و سه View داخلی با **همان registryها** (dogfooding)
- [ ] API ی JS: `gsp.registerPrimitive`، `gsp.on("mounted")`، `gsp.setTooltip`
- [ ] trampoline های nanobind برای `Plot` و `AxisRenderer`؛ گرفتن GIL در callbackها
- [x] `_repr_html_` برای Jupyter (فقط با تست محتوا؛ در خود Jupyter باز نشده)
- [ ] (بعداً) پلاگین runtime با `extern "C" gsp_register`

---

## تصمیم‌های باز (از `handoff.md` §۷)

- [ ] httpp وابستگی ثابت serve؟ بالا بردن CMake به ۳.۲۱؟
- [ ] `Optimize.cmake`: پیش‌فرض OFF؟
- [ ] ایزولاسیون پیش‌فرض: ماژول + CSS اسکوپ‌شده یا Shadow DOM؟
- [ ] three.js: commit در ریپو یا دانلود هنگام بیلد؟
- [ ] مهاجرت `EmbedTemplate` به `EmbedFile`؟
- [ ] لینک static برای httpp در wheel؟
- [ ] `RenderContext.theme` پیش‌فرض `auto`؟

---

## معیار «تمام شد» برای هر فاز

- [ ] بیلد روی Linux، macOS، Windows (GCC/Clang/MSVC) سبز
- [ ] تست‌های واحد فاز، به‌علاوه‌ی نمونه‌های موجود (`sample01..03`) بدون تغییر رفتار
- [ ] در فاز ۱ و ۲: هیچ include از httpp در `libgsp::core`
- [ ] `save()` بدون سرور کار کند
- [ ] وابستگی‌های جدید و محدودیت‌های شناخته‌شده در `docs/` ثبت شود
