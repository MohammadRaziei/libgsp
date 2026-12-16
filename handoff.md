# libgsp plotting: handoff

این سند خلاصه‌ی بحث طراحی لایه‌ی پلات‌گذاری libgsp (Figure / Axis / Plot / سرور وب) و کارهای انجام‌شده است. فهرست کارهای باقی‌مانده در `checklist.md` است.

آنچه **از کد خوانده شده** با آنچه **پیشنهاد طراحی** است جدا نوشته شده. هر جا چیزی را اجرا یا تست نکرده‌ایم، صریح گفته شده.

---

## ۱. وضعیت ریپوها

| ریپو | commit | وضعیت |
|---|---|---|
| `MohammadRaziei/libgsp` | `db51c20` (BisectionPartitioner) | سه فایل جدید در `cmake/` (untracked؛ در `libgsp-cmake-embedfile.patch` آمده) |
| `MohammadRaziei/httpp` | `0c167e6` (IPv4 parsing، ویندوز و POSIX) | فقط خوانده شد |
| `MohammadRaziei/novasvg` | `ab2d40a` | کلون شد، فعلاً لازم نیست |

یک بار به‌اشتباه `daedric/httpp` کلون شد و پاک شد. httpp مورد نظر همان `MohammadRaziei/httpp` است.

ساب‌ماژول‌های httpp (`mbedtls`، `liburlparser`، `asio`) و libgsp هنوز `init` نشده‌اند.

---

## ۲. آنچه الان در libgsp هست (خوانده‌شده)

- **`include/libgsp/plotting/`:** `Figure`، `FigureManager`، `Axis`؛ به‌علاوه `GraphSvg`.
  - `Figure`: صفحه با گرید rows×cols و ادغام سلول‌ها (`subplot({0,1})`).
  - `FigureManager`: رجیستری singleton و سرور cpp-httplib با route های `/`، `/figure/{id}`، `/status`.
  - `Axis`: فقط یک رشته‌ی `body_html` نگه می‌دارد. **این حلقه‌ی گم‌شده است**: نمی‌داند چه نوع پلاتی دارد.
- **`examples/samples/threejs-example.html`** (commit `fb84038`): فقط ۳ بعدی، با داده‌ی hard-code (۴ رأس، ۴ یال)، گرید شبیه MATLAB (`addMatlabSurfBoxGrid`)، ساقه‌ی سیگنال billboard، `OrbitControls`، `DragControls`، تولتیپ با raycasting.
- **`examples/samples/hybrid-example.html`** (commit `47657b6`): تاگل «2D (SVG)» و «3D (WebGL)». SVG حامل داده است و صحنه‌ی three از روی `circle.node` و `line.edge` ساخته می‌شود (`build3DOnce()`). SVG از `python/create_svg.py` می‌آید. از idهای سراسری استفاده می‌کند (`graphSVG`، `btn2d`، `panel3d`، ...) و با چند Axis در یک صفحه تداخل پیدا می‌کند.
- **ساب‌ماژول‌ها:** از جمله `cpp-httplib` و `mustache` (طبق `.gitmodules`).

### مشکل‌هایی که در کد دیده شد

1. `FigureManager::addFigure(const Figure&)` کپی می‌گیرد؛ تغییر بعدی روی figure اصلی به نسخه‌ی manager نمی‌رسد.
2. `getFigure` یک `const&` بدون قفل برمی‌گرداند؛ در حالت `serve` هم‌زمان با `addFigure` خطر دارد.
3. `serve` روی `0.0.0.0` گوش می‌کند.
4. سرور پشت `#ifdef __linux__` است، در حالی که cpp-httplib روی ویندوز و مک هم کار می‌کند.
5. `save()` فقط صفحه‌ی index را می‌نویسد (لینک به `/figure/N`)، یعنی بدون سرور بی‌فایده است.
6. three.js از CDN (unpkg، نسخه‌ی `0.173.0`) لود می‌شود، پس آفلاین کار نمی‌کند.
7. `EmbedTemplate.cmake` فایل را داخل `R"gsptpl(...)gsptpl"` و یک `std::string` می‌گذارد. برای three.js (صدها کیلوبایت، یک‌خطی) مناسب نیست؛ حتی `index.mustache.html` حدود ۱۹ کیلوبایت است و روی MSVC ممکن است به محدودیت طول literal بخورد (روی MSVC امتحان نشد).
8. `Optimize.cmake`: `GSP_ARCH_NATIVE` و `GSP_FAST_MATH` پیش‌فرض **ON** هستند. طبق grep، `gsp_enable_optimizations()` هیچ‌جا صدا زده نمی‌شود، پس الان بی‌اثرند؛ ولی اگر فعال شوند `-march=native` روی wheel و `-ffast-math` روی کد عددی/طیفی خطرناک است. (دست نزده‌ایم.)

---

## ۳. معماری هدف

### لایه‌ها

```
FigureManager          رجیستری figureها، save، pipeline رندر، assetها      (core)
 └─ Figure             یک صفحه، گرید rows×cols                             (core)
     └─ Axis           یک سلول = سیستم مختصات + انتخاب بک‌اند              (core)
         ├─ AxisSpec   عنوان، لیبل‌ها، limits، grid، equalAspect، theme
         ├─ View       کلید رشته‌ای: svg2d | three3d | hybrid | ...
         └─ Plot ها    لایه‌های داده، مستقل از بک‌اند (hold on)
FigureServer           سرور httpp + LiveChannel (WebSocket)               (serve)
```

- **subfigure جدا لازم نیست**: گرید و span سلول‌ها همین کار را می‌کند.
- **Axis = سیستم مختصات** (مثل `Axes` در matplotlib)، نه فقط یک سلول HTML. کار `addMatlabSurfBoxGrid` در threejs-example کار Axis است، نه Plot.
- **Plot فقط داده** تولید می‌کند: `bounds()` و لیست primitive (Point، Segment، Stem، Text، Custom). Axis `bounds` همه‌ی لایه‌ها را union می‌گیرد، limits را حل می‌کند و محور و گرید می‌کشد. هر Plot جدید خودبه‌خود روی هر سه بک‌اند کار می‌کند (به‌جای N×۳ تکه کد).
- **View بک‌اند است**: `Svg2D`، `Three3D`، `Hybrid`. `Hybrid` یعنی داده در SVG و نمای ۳ بعدی از روی آن (همان مکانیزم hybrid-example). `View` enum نیست، رشته‌ی کلید است تا extension بتواند اسم اضافه کند.
- **hold on** = هر `ax.plot(...)` یک لایه اضافه می‌کند (پیش‌فرض اضافه‌کردن؛ `clear()`/`hold(false)` برای جایگزینی). یک Axis فقط یک View دارد؛ برای inset بعداً `fig.addInset(rect)` که خودش یک Axis جدا است.

### تعامل C++ با مرورگر

- **`Fragment`** = `{html, assets, init_js}`؛ `Figure::render()` تکه‌ها را جمع می‌کند و assetهای تکراری (با `key`) را یکی می‌کند.
- **`gsp.js`** یک runtime مشترک با `GspView.mount(rootEl, data)` است؛ هیچ id سراسری نیست و هر Axis closure و CSS اسکوپ‌شده دارد.
- **ایزولاسیون:** پیش‌فرض ماژول + اسکوپ؛ Shadow DOM وقتی CSS ایزوله‌تر لازم شد؛ iframe فقط گزینه‌ی صریح (`setIsolation(Iframe)`) برای کد نامطمئن پلاگین.
- **تم:** `data-theme` روی ریشه + متغیرهای CSS (`--gsp-bg`، `--gsp-fg`)؛ رندرها رنگ را از متغیرها می‌خوانند.
- **WebGL:** مرورگرها تعداد context فعال را محدود می‌کنند (حدود ۱۶ تا در Chrome) → `mount` تنبل با `IntersectionObserver` و `dispose` هنگام خروج از دید.
- **ذخیره:** `AssetMode::Linked` (برای serve) و `Inline` (برای save). `fig->saveHtml()`، `mgr.save()`، `mgr.saveDir()`، `ax.saveSvg()`. با روش اسکوپ‌شده three.js فقط یک بار در فایل می‌آید.

### توسعه‌پذیری (کدام مکانیزم برای چه)

| نیاز | مکانیزم |
|---|---|
| نوع جدید (Plot، بک‌اند) | ارث‌بری + **NVI** (متد عمومی غیر virtual؛ فقط `computeBounds()` / `computePrimitives()` protected)، واسط کوچک با پیش‌فرض |
| ساخت با اسم (TOML، پایتون) | Registry + Factory (`PlotRegistry`، `ViewRegistry`، `AssetRegistry`) |
| رفتار کوچک جایگزین‌پذیر (colormap، تولتیپ) | Strategy (`std::function`) |
| واکنش به رویداد کاربر (درگ، کلیک) | `ax.on(name, cb)` + `LiveChannel` |
| تبدیل خروجی رندر (تم، watermark، minify) | **RenderMiddleware** به شکل پیازی `(Fragment, ctx, Next)` |
| سازگاری رندرر با primitive | `RendererCaps` (`supports3D`، `interactive`، `needsJs`، `primitives`) |
| پلاگین بارگذاری‌شده در runtime | فعلاً نه؛ بعداً C ABI (`extern "C" gsp_register`) |

### دو pipeline جدا

- **HTTP** (auth، CORS، `trusted_host`، rate limit، لاگ): روی middleware خود httpp، به شکل جفت هوک `use(before, after)`.
- **Render** (`Fragment → Fragment`): پیازی با `next`. نباید به `httpp` وابسته باشد، چون `save()` و Jupyter درخواست HTTP ندارند.

### تقسیم targetها

```
libgsp::core    گراف، سیگنال، GraphSvg، Figure/Axis/Plot، رندر به HTML، save  (بدون وابستگی HTTP)
libgsp::serve   FigureServer + LiveChannel + httpp                           (اختیاری: LIBGSP_WITH_SERVER)
```

`Figure::render()` و `Fragment` هرگز نباید هدر httpp را include کنند.

---

## ۴. دیاگرام کلاس (نسخه‌ی ۳)

همان محتوای `libgsp_plotting_classes_v3.mermaid` (با پارسر Mermaid اعتبارسنجی شد). اگر جایی رندر نشد، در mermaid.live بگذار.

```mermaid
classDiagram
direction TB

%% ===== target libgsp::core  (no HTTP dependency) =====

class FigureManager {
  +instance(name) FigureManager
  +figure(title) shared_ptr~Figure~
  +count() size_t
  +save(path)
  +saveDir(dir)
  +useRender(RenderMiddleware)
  +assets() AssetRegistry
}

class Figure {
  +setTitle(t)
  +setSubplot(rows, cols)
  +subplot(i) Axis
  +subplot(r, c) Axis
  +subplot(indices) Axis
  +render(ctx) string
  +saveHtml(path)
}

class FigureLayout {
  +rows
  +cols
  +gap_px
  +css_class
}

class Axis {
  +setView(key) Axis
  +plot(Plot) Axis
  +clear() Axis
  +hold(bool) Axis
  +setIsolation(mode) Axis
  +on(eventName, callback)
  +invalidate()
  +version() uint64
  +render(ctx) Fragment
  +saveSvg(path)
}

class AxisSpec {
  +title
  +grid
  +equalAspect
  +theme
  +resolveLimits(bounds) Limits
}

class Dim {
  +label
  +limits
  +ticks
  +scale
}

class Plot {
  <<abstract>>
  +label
  +style
  +bounds() Bounds
  +primitives() vector~Primitive~
  +version() uint64
  +renderFor(viewKey) optional~Fragment~
  #computeBounds() Bounds
  #computePrimitives() vector~Primitive~
}

class GraphPlot {
  +GraphPlot(BaseGraph, Signal)
  +setSignalScale(v)
  +setColormap(ColorStrategy)
  +setTooltip(TooltipStrategy)
}
class StemPlot
class ScatterPlot
class LinePlot
class RawHtmlPlot {
  +html
}
class UserPlot {
  <<extension>>
}

class Primitive {
  <<variant>>
  Point
  Segment
  Stem
  Text
  Custom
}

class ColorStrategy {
  <<function>>
  +call(value) Color
}
class TooltipStrategy {
  <<function>>
  +call(node) string
}

class AxisRenderer {
  <<interface>>
  +render(AxisModel, RenderContext) Fragment
  +caps() RendererCaps
}
class RendererCaps {
  +supports3D
  +interactive
  +needsJs
  +primitives
}
class Svg2DRenderer
class Three3DRenderer
class HybridRenderer
class UserRenderer {
  <<extension>>
}

class Fragment {
  +html
  +assets
  +init_js
}
class Asset {
  +key
  +kind
  +url_or_inline
  +is_gzip
}
class RenderContext {
  +axis_id
  +assetMode
  +theme
  +isolation
}

class RenderMiddleware {
  <<function>>
  +call(Fragment, RenderContext, Next) Fragment
}
class RenderPipeline {
  +use(RenderMiddleware)
  +run(Fragment, RenderContext) Fragment
}

class PlotRegistry {
  +add(name, factory)
  +create(name, Config) shared_ptr~Plot~
}
class ViewRegistry {
  +add(key, AxisRenderer)
  +get(key) AxisRenderer
}
class AssetRegistry {
  +add(key, bytes, mime, isGzip)
  +get(key) Asset
}
class Event {
  +name
  +json
}

class BaseGraph
class Signal
class GraphSvg

%% ===== target libgsp::serve  (FetchContent httpp, optional) =====

class FigureServer {
  <<serve>>
  +FigureServer(FigureManager)
  +listen(port)
  +listenAsync(port) ServerHandle
  +http() HttpServer
  +live() LiveChannel
}
class ServerHandle {
  <<serve>>
  +url() string
  +port() int
  +stop()
  +wait()
}
class LiveChannel {
  <<serve>>
  +push(figureId, axisId, version)
  +onClientEvent(callback)
  +subscribers(figureId) int
}
class HttpServer {
  <<httpp_server>>
  +use(before, after)
  +route(path, handler)
  +route_ws(path, handler)
  +bind_to_any_port()
  +stopper()
}

%% ===== relations: core =====
FigureManager "1" o-- "*" Figure : owns shared_ptr
FigureManager *-- RenderPipeline
FigureManager *-- AssetRegistry
RenderPipeline o-- RenderMiddleware : ordered
Figure *-- FigureLayout
Figure "1" o-- "1..*" Axis : cells, span shares one
Axis *-- AxisSpec
AxisSpec *-- Dim : x y z
Axis "1" o-- "*" Plot : layers, hold on
Axis ..> ViewRegistry : resolves view key
Axis ..> Event : callbacks
Axis ..> RendererCaps : checks before render

Plot <|-- GraphPlot
Plot <|-- StemPlot
Plot <|-- ScatterPlot
Plot <|-- LinePlot
Plot <|-- RawHtmlPlot
Plot <|-- UserPlot
Plot ..> Primitive : produces

GraphPlot --> BaseGraph
GraphPlot --> Signal
GraphPlot o-- ColorStrategy
GraphPlot o-- TooltipStrategy

AxisRenderer <|.. Svg2DRenderer
AxisRenderer <|.. Three3DRenderer
AxisRenderer <|.. HybridRenderer
AxisRenderer <|.. UserRenderer
AxisRenderer *-- RendererCaps
ViewRegistry o-- AxisRenderer
Svg2DRenderer ..> GraphSvg : reuses
HybridRenderer ..> Svg2DRenderer : data carrier
HybridRenderer ..> Three3DRenderer : 3D view

AxisRenderer ..> Fragment : returns
AxisRenderer ..> RenderContext : reads
Fragment *-- Asset
PlotRegistry ..> Plot : creates

%% ===== relations: serve =====
FigureServer --> FigureManager : serves
FigureServer *-- HttpServer
FigureServer *-- LiveChannel
FigureServer ..> ServerHandle : returns
FigureServer ..> AssetRegistry : serves assets
FigureServer ..> Axis : watches version
LiveChannel ..> Event : delivers client events
LiveChannel ..> HttpServer : uses route_ws
```

تغییرهای نسبت به نسخه‌ی ۲: `FigureManager` به `FigureManager` (core) و `FigureServer` (serve) تقسیم شد؛ `Hooks`/`HttpHooks` حذف شد و جایش middleware خود httpp آمد؛ `Pipeline` به `RenderPipeline` و `Middleware` به `RenderMiddleware` تغییر نام داد؛ `LiveChannel` (WebSocket) و `ServerHandle` اضافه شد؛ `Asset.is_gzip` اضافه شد.

---

## ۵. httpp: چرا و با چه شرطی

- **چرا:** `route_ws` (WebSocket) برای آپدیت زنده و رویداد کاربر؛ `stopper()` و `listen_after_bind()` برای `serveAsync()/stop()`؛ `bind_to_any_port` برای پورت آزاد؛ middleware آماده (`trusted_host`، `cors`، `rate_limit`، auth)؛ routeهای `{name}`. `trusted_host` جلوی DNS rebinding روی endpoint رویداد را می‌گیرد. (بر پایه‌ی README؛ این API ها را اجرا نکرده‌ایم.)
- **FetchContent:** httpp برای زیرپروژه‌شدن آماده است (`PROJECT_IS_TOP_LEVEL` تست و پایتون را خاموش می‌کند؛ targetهای `httpp::core` و `httpp::utils`). با `-DFETCHCONTENT_SOURCE_DIR_HTTPP=<کلون محلی>` می‌شود هم‌زمان روی هر دو کار کرد.
- **هزینه‌ها (از CMake ی httpp):**
  1. `cmake_minimum_required(3.21)` (libgsp الان ۳.۱۶).
  2. `find_package(Python3 COMPONENTS Interpreter REQUIRED)` هنگام configure.
  3. `mbedtls` همیشه بیلد می‌شود؛ `HTTPP_BUILD_CLI` پیش‌فرض ON است و باید OFF شود.
  4. submoduleهای تودرتو (و configure اول شبکه می‌خواهد).
  5. `install(TARGETS httpp_...)` بی‌قید؛ با `EXCLUDE_FROM_ALL` مهار شود.
  6. `HTTPP_BUILD_SHARED_LIBS` پیش‌فرض ON است؛ برای wheel بهتر است OFF + `CMAKE_POSITION_INDEPENDENT_CODE ON`.
- **حذف شد:** واسط `HttpServer` دو‌پیاده‌سازی (httpp/httplib). اگر httpp وابستگی ثابت serve باشد، لایه‌ی اضافه است.

### نظر درباره‌ی middleware ی خود httpp

مدل جفت هوک (`before` برمی‌گرداند `true` = «جواب دادم»، `after` معکوس) ساده و سریع است. نقطه‌ضعف‌ها: `next()` ندارد (نمی‌شود دور handler scope ساخت)، جای state هر درخواست باید چک شود، و `forwarded_headers` استثنایی بیرون از `use()` است. وضعیت exception در یک `after` hook را نفهمیدیم و تستی برایش ندیدیم.

---

## ۶. کارهای انجام‌شده: patch

فایل: `libgsp-cmake-embedfile.patch` (۲۰۹ خط اضافه، ۳ فایل). با `git apply --check` روی کلون تمیز تأیید شد.

```
git apply libgsp-cmake-embedfile.patch
```

| فایل | شرح |
|---|---|
| `cmake/EmbedFile.cmake` | از httpp کپی و برای libgsp تنظیم شد: نام‌ها `GSP_EMBED_*`، `include_guard`، گارد CMake < 3.18 (بدون فشرده‌سازی + یک هشدار). |
| `cmake/utils/embedded_files.in.hpp` | بدون تغییر. |
| `cmake/CopyRuntimeDlls.cmake` | تابع `gsp_copy_runtime_dlls`، شرط `WIN32 AND BUILD_SHARED_LIBS AND CMake>=3.21`. **فقط ویندوز؛ روی ویندوز تست نشده.** |

**هنوز به `CMakeLists.txt` اصلی وصل نشده‌اند** (فایل asset ای در ریپو نیست).

### نتیجه‌ی تست `EmbedFile` (پروژه‌ی تستی بیرون از ریپو، GCC، CMake از pip)

- JS یک‌خطی ~۱ MB با `)"` و یونیکد، فایل باینری ۱۰۰ KB با بایت صفر، فایل خالی: هر شش حالت (فشرده و خام) بایت‌به‌بایت با `cmp` یکی بودند.
- reconfigure در پوشه‌ی تازه، هش `gz.hpp` یکسان؛ یعنی بیلد reproducible.
- JS تستی: ۱٫۰۶ MB → ۱۱۶ KB gzip. **این عدد خوشبینانه است** (متن تکراری)؛ روی `three.module.min.js` واقعی کمتر فشرده می‌شود.
- زمان: آرایه‌ی بایتی ~۲٫۵ ثانیه، `GSP_EMBED_AS_ARRAY=OFF` ~۰٫۴ ثانیه (GCC).
- `COMPRESS=OFF` و CMake قدیمی شبیه‌سازی‌شده (`set(CMAKE_VERSION 3.16.0)`): fallback بدون فشرده‌سازی درست، و هشدار.
- **فشرده‌سازی فایل باینری تصادفی آن را کمی بزرگ‌تر کرد** (۱۰۰٬۰۰۴ → ۱۰۰٬۰۵۷)؛ `COMPRESS` فقط برای متن (js/css/html/svg).
- تست نشده: MSVC، ویندوز، macOS.

### نحوه‌ی استفاده

```cmake
include(EmbedFile)
embed_files(
  OUTPUT    ${CMAKE_CURRENT_BINARY_DIR}/generated/assets.hpp
  NAMESPACE gsp::assets
  COMPRESS
  FILES three_module_min_js ${PROJECT_SOURCE_DIR}/src/assets/three.module.min.js
        gsp_js              ${PROJECT_SOURCE_DIR}/src/assets/gsp.js)
```

```cpp
if (gsp::assets::three_module_min_js_is_gzip)
    res.set_header("Content-Encoding", "gzip");
```

حالت `Inline` (save) به بایت‌های خام نیاز دارد: یا نسخه‌ی غیر فشرده هم embed کن (~۷۰۰ KB اضافه) یا در مرورگر با `DecompressionStream('gzip')` باز کن.

---

## ۷. تصمیم‌های باز (نیاز به نظر تو)

1. httpp وابستگی اجباری serve باشد (پیشنهاد: بله، با `LIBGSP_WITH_SERVER`)، و آیا بالا بردن `cmake_minimum_required` به ۳.۲۱ قابل‌قبول است؟
2. `Optimize.cmake`: پیش‌فرض `GSP_ARCH_NATIVE` و `GSP_FAST_MATH` را OFF کنیم؟ (دست نزده‌ایم.)
3. ایزولاسیون پیش‌فرض: ماژول + CSS اسکوپ‌شده، یا Shadow DOM از ابتدا؟
4. تحویل assetها: three را در ریپو commit کنیم (`src/assets/`) یا هنگام بیلد با npm بگیریم؟
5. قالب‌ها (`EmbedTemplate`) هم به `EmbedFile` مهاجرت کنند یا فعلاً بمانند؟
6. wheel پایتون: httpp به‌صورت static لینک شود؟
7. مقدار پیش‌فرض `RenderContext.theme`: `auto`؟

---

## ۸. ریسک‌ها و نکته‌ها

- **GIL و ترد:** callbackها روی threadهای سرور اجرا می‌شوند. قانون: callback وضعیت را عوض کند و `invalidate()` صدا بزند؛ قفل را هنگام صدا زدن callback نگه ندار. callbackهای پایتون باید GIL بگیرند (trampoline در nanobind).
- **امنیت:** پیش‌فرض `127.0.0.1` + `trusted_host`؛ باز کردن روی شبکه فقط با گزینه‌ی صریح.
- **ABI:** پلاگین C++ فقط همراه سورس؛ برای `.so` جدا رابط C لازم است.
- **dogfooding:** `SvgPlot`، `GraphPlot` و سه View ی داخلی با همان registryها ثبت شوند.
- **ترتیب کار:** `checklist.md` را ببین.
