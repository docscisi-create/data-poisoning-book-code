# تسميم البيانات في تعلّم الآلة: البرامج المرافقة للكتاب
# Data Poisoning in Machine Learning: companion programs

البرامج المرافقة لكتاب **«تسميم البيانات في تعلّم الآلة: الهجمات والدفاعات خطوة بخطوة بلغة بايثون»**.

**المؤلفان:** أ.م.د. حنان عبد الولي عبد الله، أ.م.د. ياسمين مكي محي الدين

Code for the Arabic textbook *Data Poisoning in Machine Learning: Attacks and Defenses in Python*. Every number and figure in the book comes from these programs.

## التشغيل / Running

```bash
pip install -r requirements.txt
python -m dpbook.ch03_label_flipping
```

كل التجارب تعمل على المعالج المركزي (CPU). تُحفظ النتائج في `out/results/` والأشكال في `out/figures/` (أو المجلد المحدّد في `DPBOOK_OUT`). تُنزَّل مجموعات البيانات العامة تلقائياً عند أول تشغيل: MNIST وFashion-MNIST ومجموعة رسائل SMS Spam، إضافة إلى Breast Cancer Wisconsin وDigits من scikit-learn.

All experiments run on a CPU. Public datasets download on first use.

**Google Colab:** افتح `data_poisoning_book.ipynb` في Colab وشغّل الخلايا بالترتيب.

## البرامج وتنفيذها / Programs and runs

### الفصلان 1 و2: مخطط سطح الهجوم وتصنيف الهجمات ومجموعات البيانات
*Ch. 1-2: attack surface, taxonomy, datasets*: `python -m dpbook.ch01_02_diagrams`

![ch01_02_diagrams](gifs/ch01_02_diagrams.gif)

### الفصل 3: قلب التسميات
*Ch. 3: label flipping*: `python -m dpbook.ch03_label_flipping`

![ch03_label_flipping](gifs/ch03_label_flipping.gif)

### الفصل 4: التسميم الأمثل بالتدرّج وهجوم المجموعة الفرعية
*Ch. 4: optimized (gradient) poisoning, subpopulation attack*: `python -m dpbook.ch04_optimized_poisoning`

![ch04_optimized_poisoning](gifs/ch04_optimized_poisoning.gif)

### الفصل 5: الهجمات بتسميات صحيحة (تصادم السمات)
*Ch. 5: clean-label feature collision*: `python -m dpbook.ch05_clean_label`

![ch05_clean_label](gifs/ch05_clean_label.gif)

### الفصل 6: هجمات الباب الخلفي
*Ch. 6: backdoor attacks (BadNets, blended)*: `python -m dpbook.ch06_backdoor`

![ch06_backdoor](gifs/ch06_backdoor.gif)

### الفصل 7: التسميم في التعلّم الاتحادي
*Ch. 7: poisoning federated learning*: `python -m dpbook.ch07_federated`

![ch07_federated](gifs/ch07_federated.gif)

### الفصل 8: تسميم النصوص والنماذج اللغوية وRAG
*Ch. 8: text, LLM and RAG poisoning*: `python -m dpbook.ch08_text_llm`

![ch08_text_llm](gifs/ch08_text_llm.gif)

### الفصل 9: كشف التسميم
*Ch. 9: detecting poisoned data*: `python -m dpbook.ch09_detection`

![ch09_detection](gifs/ch09_detection.gif)

### الفصل 10: التدريب المتين والدفاعات المُثبتة
*Ch. 10: robust training and certified defenses*: `python -m dpbook.ch10_robust`

![ch10_robust](gifs/ch10_robust.gif)

### الفصل 11: دراسة حالة متكاملة
*Ch. 11: end-to-end case study*: `python -m dpbook.ch11_case_study`

![ch11_case_study](gifs/ch11_case_study.gif)

## المجلدات / Layout

- `dpbook/`: وحدة لكل فصل، و`common.py` للأدوات المشتركة وتنزيل البيانات.
- `results/`: نتائج JSON التي أُخذت منها أرقام الكتاب.
- `figures/`: أشكال الكتاب.
- `gifs/`: صور متحركة لتشغيل كل برنامج، تُبنى من مخرجات التشغيل في `logs/` بالأمر `python make_gifs.py`.
- `data_poisoning_book.ipynb`: دفتر Colab يشغّل الفصول ويعرض أشكالها.

