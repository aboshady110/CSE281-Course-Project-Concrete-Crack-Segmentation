"""Build an Arabic discussion guide with English speaking prompts."""
from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/CSE281_Discussion_Study_Guide.html"

members = [
    ("Ahmed Abdelrahman", "Integration and data", "0:00–2:00", [
        (2, "المشكلة والبيانات", "المستخدم مفتش خرسانة يحتاج قناع شروخ ونسبة مساحة. فقد شرخ قد يؤخر الفحص، والإنذارات الكاذبة تزود المراجعة. الصورة تتحول من BGR إلى grayscale بنوع uint8، ثم إلى 512×512. استخدم صورة 402 ووضح الفرق بين الصورة والمرجع والتنبؤ. قياسات 321 صورة تطوير أظهرت تفاوت إضاءة بين المناطق، وده سبب تجربة العتبة المحلية.",
         "Our user is a concrete inspector. We return a binary crack mask and an area fraction. We use IoU to measure overlap with the reference. Uneven illumination motivated local thresholding.",
         "src/data.py: load_image يحول اللون ويغير الحجم، وload_mask يستخدم nearest-neighbour ويحوله إلى 0 و1. في بيانات التطوير وسيط مدى متوسطات 16 منطقة 48.6 درجة شدة، وهو مؤشر يتأثر بالمحتوى أيضًا."),
        (3, "ربط المراحل", "ابدأ بالصورة ثم Butterworth ثم gamma ثم Gaussian ثم adaptive threshold ثم closing وfill holes وإزالة المكونات الصغيرة. قاموس stages يحتفظ بالصور الوسيطة وstage_seconds بالزمن. اشرح إن الإعدادات النهائية في configs/final.json.",
         "Pipeline C connects frequency filtering, enhancement, local thresholding and morphology. The stage dictionary lets us inspect each intermediate result.",
         "src/pipeline.py: pipeline_c يستدعي pipeline_b بعد مرشح التردد، ثم closing وfill_holes وremove_small_objects. run_pipeline يحسب المساحة والمكونات."),
        (4, "قراءة مخرجات التشغيل", "النسبة area_ratio هي عدد بكسلات الشرخ على كل البكسلات. في المثال المعروض حوالي 1.71%. component_count عدد المناطق المتصلة وقد يكون للشرخ الواحد أكثر من جزء. اعرض الأمر في نهاية العرض على صورة جديدة.",
         "The command exports the mask and optional stage images. The area fraction is the number of foreground pixels divided by all pixels. Components describe connected regions.",
         "src/run_pipeline.py: يقرأ الإعدادات ويكتب PNG ويطبع JSON فيه الزمن وعدد البكسلات والمكونات. المساحة نسبة بكسلات وليست قياسًا هندسيًا بالمتر.")
    ], ("ليه IoU؟", "يقيس تداخل القناع والمرجع ويعاقب البكسلات الزائدة والمفقودة. لا يقيس خطورة الشرخ الإنشائية.")),
    ("Mohamed Tamer", "Restoration and frequency", "2:00–3:25", [
        (5, "الضوضاء والاستعادة", "ضوضاء salt-and-pepper تغير بعض البكسلات إلى 0 أو 255. الوسيط يستبدل البكسل بوسيط جيرانه، فيزيل القيم المتطرفة غالبًا. المثال 402 يستخدم مستوى 0.10 وبذرة 42. PSNR ارتفع من 14.96 إلى 33.61 dB مقارنة بالصورة النظيفة.",
         "We added controlled salt-and-pepper noise to a development image. Median filtering suppresses isolated extreme pixels. PSNR improved from 14.96 to 33.61 decibels in this example.",
         "src/restoration.py: median_filter يستخدم نافذة k×k، وsrc/data.py يولد الضوضاء ببذرة ثابتة. PSNR الأعلى يشير إلى خطأ تربيعي أقل في الاستعادة."),
        (6, "مرشح Butterworth", "الـ FFT ينقل الصورة إلى الترددات. D المسافة من مركز طيف الترددات، وD0 حد القطع وn رتبة المرشح. عند D=D0 الاستجابة 0.5. الإعداد النهائي 40 و2. تقليل الترددات العالية قد يزيل تفاصيل شروخ رفيعة أيضًا.",
         "The Butterworth response is one divided by one plus the ratio D over D0 raised to twice the order. At the cutoff, the response is 0.5.",
         "src/frequency.py: fft2 ثم fftshift، نضرب في H، وبعدها ifftshift وifft2. لا تعتبر D0 ترددًا بوحدة هرتز، هو مسافة على شبكة الطيف."),
        (7, "قراءة الطيف", "المركز يمثل الترددات المنخفضة، والمناطق الأبعد تمثل تغيرات أسرع. الصورة المعروضة تستخدم log(1+|F|) لسهولة الرؤية. الطيفان مطبعان بشكل مستقل للعرض، فلا تقارن السطوع كقياس مطلق.",
         "The log spectrum makes frequency components visible. Filtering attenuates high frequencies, but aggressive cutoffs can remove useful crack detail.",
         "src/frequency.py: log_spectrum للعرض فقط، وapply_filter يعيد الصورة المكانية ويقص القيم إلى 0–255. قارن cutoffs على بيانات التطوير.")
    ], ("ليه الوسيط مش دائمًا الأفضل؟", "مفيد للضوضاء النبضية وقد يمحو التفاصيل الرفيعة. نوع الضوضاء وحجم النافذة يغيران النتيجة.")),
    ("Yousef Walled", "Segmentation", "3:25–4:50", [
        (8, "مقارنة العتبات", "العتبة العامة تستخدم قيمة واحدة لكل الصورة. Otsu يختار حدًا من توزيع الشدة. العتبة المحلية تحسب متوسطًا حول كل بكسل، وده يساعد مع تغير الإضاءة. الصورة نفسها مستخدمة في المقارنة.",
         "Global thresholding uses one value. Otsu selects a threshold from the histogram. Adaptive thresholding uses a local neighbourhood to handle illumination changes.",
         "src/segmentation.py: otsu_level يحسب تباين الفئتين ويختار القيمة التي تعظمه. global_threshold يختار البكسلات الداكنة."),
        (9, "القرار المحلي", "النافذة Gaussian حجمها 15، والـ offset يساوي 4. البكسل يصبح شرخًا إذا كانت شدته أقل من أو تساوي المتوسط المحلي ناقص 4. المتوسط موزون، والحواف تستخدم تكرار أقرب بكسل.",
         "For each pixel we compare intensity with the rounded local Gaussian mean minus four. The window size is fifteen. The offset controls how dark a pixel must be.",
         "adaptive_threshold يقرب local_mean إلى int16 ثم يقارن. للنوافذ الكبيرة يستخدم filter2D للتسريع، والكود الصغير يحسب الالتفاف بـ NumPy. اختبرنا التطابق على حالات محددة."),
        (10, "الحواف وحدودها", "Sobel يقيس تغير الشدة في اتجاهين ويجمعهما باستخدام hypot. الحواف تظهر ملمس الخرسانة أيضًا، وقد تعطي حدين للشرخ. نستخدمها للتشخيص، والقناع النهائي يأتي من العتبة والمورفولوجي.",
         "Sobel highlights intensity changes in two directions. Texture can also produce edges, so the final region mask uses local thresholding and morphology.",
         "gradient يعيد magnitude وorientation. فيه Roberts وPrewitt أيضًا. لا تقل إن Sobel مرحلة إلزامية في C.")
    ], ("ماذا يحدث لو زاد offset؟", "في المقارنة الداكنة يصبح الشرط أشد، فتقل البكسلات المختارة غالبًا وقد نفقد أجزاء من الشرخ.")),
    ("Omar Ashraf Elsaed", "Morphology and evaluation", "4:50–6:15", [
        (11, "تنظيف القناع", "closing هو dilation ثم erosion، وقد يصل الفجوات القصيرة. ملء الثقوب يملأ خلفية محاطة بالمقدمة. حذف المكونات الصغيرة يزيل المناطق الأقل من 4 بكسلات. العنصر البنيوي ellipse بحجم 3.",
         "Closing connects short gaps. Hole filling removes enclosed background holes, and size filtering removes components smaller than four pixels.",
         "src/morphology.py: dilate وerode يعتمدان على العنصر البنيوي. fill_holes يستخدم SciPy مع تنفيذ مرجعي للـ BFS. قياس المكونات يستخدم اتصال 8 جيران."),
        (12, "حساب IoU", "في المثال A={1,2,3} وB={2,3,4}، التقاطع عنصران والاتحاد أربعة، إذن IoU=0.5. لو القناعين فارغين يعيد الكود 1. مساحة الشرخ وحدها لا تكفي لقياس صحة مكانه.",
         "IoU is intersection divided by union. In this example two pixels overlap and four belong to the union, so IoU is 0.5.",
         "src/metrics.py: يحول القناعين إلى bool ويتحقق من الأبعاد. tests/test_metrics.py يحتوي اختبارات الحالات الصغيرة."),
        (13, "حالة الفشل 297", "اعرض القناع المرجعي والتنبؤ في الشكل. النتيجة 0.1263 لأن أجزاء باهتة مفقودة. راجع صور المراحل لتحديد أين اختفت التفاصيل. مقترح تحسين التباين أو مرشحات خطوط متعددة المقاييس يحتاج دراسة تطوير جديدة.",
         "Case 297 has IoU 0.1263. Faint crack segments are missing. We would evaluate contrast enhancement or multi-scale line filtering on development data.",
         "experiments/results/final/failure_review.csv يسجل السبب والمقترح لـ20 حالة. التوزيع 12 ملمس، 5 تباين منخفض، 2 منطقة شرخ عريضة، 1 إضاءة غير متساوية.")
    ], ("ما الفرق بين opening وclosing؟", "opening هو erosion ثم dilation لإزالة نتوءات صغيرة، وclosing هو العكس وقد يصل الفجوات.")),
    ("Mohamed Hosny", "Dataset readiness and experiments", "6:15–7:40", [
        (14, "تقسيم البيانات", "عدد الأزواج 458. نطابق أسماء الصور والأقنعة، ثم نخلط بقيمة seed=42. الناتج 321 للتطوير و137 للاختبار. ثبّت الإعدادات باستخدام التطوير قبل تقييم الاختبار. تغيير حجم القناع يستخدم nearest-neighbour لحفظ الفئات.",
         "We matched image and mask filenames and used seed 42 for a fixed split of 321 development and 137 test images. Parameters were selected on development data.",
         "src/data.py: list_pairs يرتب الأسماء، وsplit_dev_test يخلط نسخة من القائمة. راجع data/README.md لمصدر البيانات وطريقة تجهيزها."),
        (15, "تجارب إزالة المراحل", "كل تجربة تغير عاملًا واحدًا. السجل يحتوي الإعدادات والبذرة والزمن ومتوسط IoU. المرجع 0.4209 على التطوير، وبدون gamma وصل 0.4406 في الدراسة اللاحقة للتجميد. احتفظنا بنتيجة الاختبار للإعداد المجمد، وأي اختيار جديد يحتاج تحققًا مستقلًا.",
         "Each ablation changes one stage. Removing gamma improved development IoU from 0.4209 to 0.4406 after freezing. A revised choice needs fresh independent validation.",
         "experiments/final_ablation.py يغير الإعداد ويحسب النتائج على التطوير. راجع milestone5_log.csv وفرق بين تجارب التطوير والاختبار."),
        (16, "النتائج والبونص", "على 137 صورة اختبار، متوسط IoU للـ C يساوي 0.4343، والعتبة الثابتة 0.3844، وOtsu مع opening يساوي 0.0714. ضغط RLE كان 24.5 مرة مقابل uint8، وPNG أصغر في العينة. تسريع ملء الثقوب 43.5 مرة في القياس المسجل، ويتغير حسب الجهاز.",
         "On 137 held-out images, final C achieved mean IoU 0.4343. The fixed threshold achieved 0.3844 and Otsu with opening 0.0714. Our measured bonuses include lossless RLE, speed and CI.",
         "summary.json يحوي النتائج لكل طريقة، وbonus_summary.json يحوي قياسات البونص. اختبارات CI عددها 42 في النسخة المسجلة. لا تدّعِ أن RLE أصغر من PNG.")
    ], ("ليه C أفضل رغم إنه أعقد؟", "تحسن متوسط IoU بحوالي 0.050 عن العتبة الثابتة على الاختبار، مع تكلفة زمنية أعلى. لا يثبت التعميم على مواقع جديدة.")),
]

def ar(t):
    return '<p dir="rtl">' + escape(t) + '</p>'

def en(t):
    return '<p class="english" dir="ltr">' + escape(t) + '</p>'

def main():
    parts = ['''<!doctype html><html lang="ar"><meta charset="utf-8"><title>CSE281 Discussion Guide</title>
    <style>
    @page { size:A4; margin:15mm 16mm; }
    * { box-sizing:border-box; } body {font-family:Arial,"Segoe UI",Tahoma,sans-serif; color:#17333e; margin:0; font-size:12pt; }
    section {break-after:page;} section:last-child {break-after:auto;}
    .k {font-size:10pt;color:#087f79;letter-spacing:1px;font-weight:bold;border-top:4px solid #087f79;padding-top:8px}
    h1 {font-size:25pt;margin:8px 0;color:#123440} h2 {font-size:17pt;margin:15px 0 5px;color:#087f79}
    h3 {font-size:12pt;margin:10px 0 3px;color:#123440}
    p {line-height:1.55;margin:4px 0 7px} p[dir=rtl] {text-align:right}
    .english {background:#e8f2ef;border-left:3px solid #087f79;padding:7px 10px;font-size:10.5pt;line-height:1.4}
    .code {font-size:10pt;color:#405b66} .meta {color:#526975;font-size:11pt}
    .qa {border-top:1px solid #b9ceca;margin-top:12px;padding-top:5px}
    </style><body>''']
    parts.append('<section><div class="k">CSE281 / FINAL DISCUSSION</div><h1>دليل مذاكرة المناقشة</h1>')
    parts.append(ar("كل عضو يبدأ بالسلايدات المحددة له، ويفهم بقية المسار لأن السؤال الفردي ممكن يكون عن أي جزء. النص الإنجليزي مقترح للكلام، والشرح العربي للمذاكرة. راجعوا توزيع العمل الفعلي قبل العرض."))
    parts.append('<h2>ترتيب العرض</h2>')
    for name, role, time, slides, qa in members:
        parts.append(en(f"{name} | Slides {slides[0][0]}–{slides[-1][0]} | {time} | {role}"))
    parts.append(ar("سلايد 1 مقدمة قصيرة لأحمد. بعد سلايد 16 يبدأ التشغيل الحي من 7:40 إلى 10:00. آخر خمس دقائق للأسئلة الفردية. اتدربوا بمؤقت وافتحوا ملفات المشروع محليًا."))
    parts.append('<h2>الفكرة العامة</h2>')
    parts.append(ar("صورة خرسانة ← تدرج رمادي ← مرشح تردد ← تحسين وتنعيم ← عتبة محلية ← مورفولوجي ← قناع وقياسات. التقييم يقارن القناع بمرجع على صور اختبار محفوظة. النتائج تعليمية وتحتاج تحققًا مستقلًا قبل أي قرار إنشائي."))
    parts.append('</section>')
    for name, role, time, slides, qa in members:
        parts.append(f'<section><div class="k">CSE281 / {escape(role.upper())}</div><h1>{escape(name)}</h1><div class="meta">Slides {slides[0][0]}–{slides[-1][0]} | {time}</div>')
        for number, title, explanation, speech, code in slides:
            parts.append(f'<h2>Slide {number} · {escape(title)}</h2>')
            parts.append(ar(explanation))
            parts.append('<h3>Suggested speech</h3>' + en(speech))
            parts.append('<div class="code">' + ar(code) + '</div>')
        parts.append('<div class="qa"><h3>سؤال متوقع</h3>' + ar(qa[0] + " " + qa[1]) + '</div></section>')
    parts.append('<section><div class="k">CSE281 / LIVE DEMO</div><h1>التشغيل والمناقشة</h1>')
    parts.append(ar("افتح التيرمنال من مجلد المشروع والبيئة مثبتة. احفظ صورة جديدة باسم image.jpg أو استخدم مسارها الحقيقي. شغّل الأمر التالي، وافتح القناع والصور الوسيطة. لو الصورة بصيغة مختلفة استخدم اسمها الفعلي."))
    parts.append(en("python -m src.run_pipeline image.jpg --config configs/final.json --output mask.png --stages-dir stages"))
    parts.append(ar("اشرح JSON عند التشغيل، وافتح stages/threshold_mask.png ثم mask.png. لو النتيجة ضعيفة، اشرح ما تراه وارجع إلى حالة الفشل 297 في سلايد 13. جهز الفيديو على Canvas مسبقًا للتوثيق وجرّب التشغيل الحي قبل الموعد."))
    parts.append('<h2>أسئلة لكل الفريق</h2>')
    for q, a in [
        ("كيف تمنع تسرب الاختبار؟", "نستخدم split ثابتًا ونختار الإعدادات على التطوير. نتائج الاختبار للقياس بعد التجميد."),
        ("ما الفرق بين A وB وC؟", "A تحسين تباين وgamma وOtsu. B gamma وتنعيم وعتبة محلية. C يضيف المورفولوجي، والنسخة المجمدة تستخدم Butterworth قبل B."),
        ("كيف تحسب PSNR؟", "10 log10(255²/MSE). في الصور المتطابقة MSE يساوي صفرًا وPSNR لا نهائي."),
        ("كيف تعيد النتائج؟", "اتبع README لتثبيت المتطلبات وتجهيز البيانات. أمر التقييم موجود في قسم Reproduction ويكتب إلى مجلد نتائج جديد."),
        ("ما حدود المشروع؟", "الملمس والإضاءة والتصغير قد يخفون شروخًا أو يخلقون إنذارات. نحتاج صور مواقع جديدة ومرجعًا مستقلًا للتحقق."),
        ("كيف تثبت البونص؟", "اعرض bonus_summary.json وbonus_results.csv واختبارات GitHub Actions. وضّح أساس المقارنة وظروف قياس السرعة.")
    ]:
        parts.append(ar(q + " " + a))
    parts.append(ar("قبل المناقشة افتح التقرير عند جدول المساهمات، وسجل التجارب، وملف الإعدادات، والريبو عند الإصدار النهائي. كل عضو يراجع كوده ومساهمته الفعلية."))
    parts.append('</section></body></html>')
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(OUT)

if __name__ == "__main__":
    main()
