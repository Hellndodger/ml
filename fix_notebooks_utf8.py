import json
from pathlib import Path
import nbformat

base = Path(r'd:\2026-4-1\ml\machine-learning')

notebook_specs = {
    'ml-2': {
        'cells': [
            "# Лабораторна 2. Лінійна регресія та оцінка якості моделі\n\nУ цій лабораторній ми вивчаємо одну з найважливіших моделей машинного навчання — лінійну регресію.\n\n## Що будемо вивчати\n- розуміння задачі регресії;\n- роботу з ознаками та цільовою змінною;\n- розбиття даних на train/test;\n- навчання моделі;\n- оцінку якості прогнозів;\n- візуалізацію результатів.\n\n## Основна ідея\nЛінійна регресія шукає залежність між ознаками $X$ і ціллю $y$ у вигляді:\n\n$$y = w_0 + w_1 x_1 + w_2 x_2 + \\dots + w_n x_n$$\n\nде $w_i$ — ваги, а $w_0$ — зміщення.\n\nДля стабільного навчання часто потрібна нормалізація ознак.\n\nЯкщо в курсі задано інший датасет, просто замініть блок завантаження даних на свій CSV/Excel файл.\n",
            "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\nprint('Python OK')\nprint('NumPy:', np.__version__)\nprint('Pandas:', pd.__version__)\nprint('Matplotlib:', plt.matplotlib.__version__)\n",
            "## 1. Завантаження даних\n\nУ цьому прикладі використаємо вбудований набір `load_diabetes` з `scikit-learn`. Це стандартний датасет для задач регресії.\n\nЯкщо у вас є свій CSV, можна виконати: `pd.read_csv('train.csv')`.\n",
            "from sklearn.datasets import load_diabetes\nfrom sklearn.model_selection import train_test_split\n\nX, y = load_diabetes(return_X_y=True)\nprint('Форма X:', X.shape)\nprint('Форма y:', y.shape)\nprint('Перші 5 значень цілі:')\nprint(y[:5])\n\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=0.2, random_state=42\n)\n\nprint('X_train:', X_train.shape)\nprint('X_test:', X_test.shape)\n",
            "## 2. Навчання лінійної регресії\n\nМи використовуємо `StandardScaler`, щоб нормалізувати ознаки перед навчанням.\n",
            "from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LinearRegression\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n\nmodel = make_pipeline(\n    StandardScaler(),\n    LinearRegression()\n)\n\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)\n\nmae = mean_absolute_error(y_test, y_pred)\nmse = mean_squared_error(y_test, y_pred)\nr2 = r2_score(y_test, y_pred)\n\nprint('MAE:', round(mae, 4))\nprint('MSE:', round(mse, 4))\nprint('R^2:', round(r2, 4))\nprint('Перші 10 прогнозів:', np.round(y_pred[:10], 2))\nprint('Справжні значення:', np.round(y_test[:10], 2))\n",
            "## 3. Візуалізація результатів\n\nГрафік реальних і прогнозованих значень показує, наскільки добре модель відповідає даним.\n",
            "plt.figure(figsize=(8, 6))\nplt.scatter(y_test, y_pred, alpha=0.7)\nplt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)\nplt.xlabel('Реальне значення')\nplt.ylabel('Прогноз')\nplt.title('Лінійна регресія: реальні vs прогнозовані значення')\nplt.grid(True, alpha=0.3)\nplt.show()\n",
            "## 4. Якщо дані завантажуються з CSV\n\nОсь приклад для власного файлу: `train.csv` або `data.csv`.\n",
            "# df = pd.read_csv('train.csv')\n# X = df.drop(columns=['target'])\n# y = df['target']\n# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n# model = make_pipeline(StandardScaler(), LinearRegression())\n# model.fit(X_train, y_train)\n# print('R^2:', model.score(X_test, y_test))\n",
            "## Висновок\n\nЛінійна регресія — це базова модель для задач регресії. Основні кроки: підготовка даних, розбиття на train/test, нормалізація, навчання, оцінка й візуалізація.\n\nРезультат можна використовувати на реальних даних, якщо правильно вказати ознаки та цільову змінну.\n",
        ],
    },
    'ml-3': {
        'cells': [
            "# Лабораторна 3. Класифікація: логістична регресія та k-NN\n\nУ цій роботі ми вивчаємо класифікацію — задачу, де треба віднести об’єкт до одного з класів.\n\n## Основні поняття\n- клас / label;\n- ознаки / features;\n- train та test;\n- accuracy, precision, recall, F1-score;\n- confusion matrix.\n\n## Моделі, які ми розберемо\n- логістична регресія;\n- k-Nearest Neighbors (k-NN).\n",
            "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom sklearn.datasets import load_breast_cancer\nfrom sklearn.model_selection import train_test_split\n\nX, y = load_breast_cancer(return_X_y=True)\nprint('Розмір X:', X.shape)\nprint('Розмір y:', y.shape)\nprint('Унікальні мітки:', np.unique(y))\n\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=0.25, random_state=42, stratify=y\n)\n\nprint('X_train:', X_train.shape)\nprint('X_test:', X_test.shape)\n",
            "## 1. Логістична регресія\n\nЛогістична регресія добре працює там, де треба віднести об’єкт до одного з двох класів.\n",
            "from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import accuracy_score, classification_report, confusion_matrix\n\nlogreg = make_pipeline(\n    StandardScaler(),\n    LogisticRegression(max_iter=5000, random_state=42)\n)\nlogreg.fit(X_train, y_train)\ny_pred_log = logreg.predict(X_test)\n\nacc_log = accuracy_score(y_test, y_pred_log)\ncm_log = confusion_matrix(y_test, y_pred_log)\n\nprint('Accuracy логістичної регресії:', round(acc_log, 4))\nprint('Матриця помилок:')\nprint(cm_log)\nprint('\\nClassification report:\\n')\nprint(classification_report(y_test, y_pred_log))\n",
            "## 2. k-Nearest Neighbors (k-NN)\n\nk-NN класифікує новий об’єкт за найближчими сусідами у просторі ознак.\n",
            "from sklearn.neighbors import KNeighborsClassifier\n\nknn = KNeighborsClassifier(n_neighbors=5)\nknn.fit(X_train, y_train)\ny_pred_knn = knn.predict(X_test)\n\nacc_knn = accuracy_score(y_test, y_pred_knn)\ncm_knn = confusion_matrix(y_test, y_pred_knn)\n\nprint('Accuracy k-NN:', round(acc_knn, 4))\nprint('Матриця помилок:')\nprint(cm_knn)\nprint('\\nClassification report:\\n')\nprint(classification_report(y_test, y_pred_knn))\n",
            "## 3. Порівняння моделей\n\nПорівнюємо точність обох алгоритмів.\n",
            "models = {\n    'Logistic Regression': y_pred_log,\n    'k-NN': y_pred_knn,\n}\n\nfor name, pred in models.items():\n    acc = accuracy_score(y_test, pred)\n    print(f'{name}: accuracy = {acc:.4f}')\n",
            "from sklearn.model_selection import cross_val_score\n\ncv_scores = cross_val_score(\n    logreg,\n    X,\n    y,\n    cv=5,\n    scoring='accuracy'\n)\nprint('CV scores:', np.round(cv_scores, 4))\nprint('Mean CV accuracy:', round(cv_scores.mean(), 4))\n",
            "## Висновок\n\nЛогістична регресія і k-NN є базовими, але дуже корисними моделями для класифікації.\n\nДля реальних задач важливо не лише навчити модель, а й оцінити її на валідації та зрозуміти, які помилки вона робить.\n",
        ],
    },
    'ml-4': {
        'cells': [
            "# Лабораторна 4. Support Vector Machine (SVM) та kernel trick\n\nSVM — один із найсильніших алгоритмів для класифікації.\n\n## Ідея методу\nSVM шукає гіперплощину, яка максимально віддалена від обох класів.\n\n## Якщо дані не лінійно відокремлюються\nДля складних наборів даних використовують ядра (kernel trick):\n- RBF kernel;\n- polynomial kernel;\n- sigmoid kernel.\n",
            "import numpy as np\nimport matplotlib.pyplot as plt\nfrom sklearn.datasets import make_moons\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\n\nX, y = make_moons(n_samples=400, noise=0.25, random_state=42)\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=0.2, random_state=42, stratify=y\n)\n\nprint('X_train shape:', X_train.shape)\nprint('y_train shape:', y_train.shape)\nprint('Кількість класів:', np.unique(y))\n",
            "## 1. Навчання SVM з RBF kernel\n",
            "from sklearn.pipeline import make_pipeline\nfrom sklearn.svm import SVC\nfrom sklearn.metrics import accuracy_score, classification_report\n\nsvm_model = make_pipeline(\n    StandardScaler(),\n    SVC(kernel='rbf', C=2.0, gamma='scale', random_state=42)\n)\nsvm_model.fit(X_train, y_train)\ny_pred = svm_model.predict(X_test)\n\nprint('Accuracy SVM:', round(accuracy_score(y_test, y_pred), 4))\nprint(classification_report(y_test, y_pred))\n",
            "## 2. Візуалізація границі рішень\n",
            "x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1\ny_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1\nxx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))\n\nZ = svm_model.predict(np.c_[xx.ravel(), yy.ravel()])\nZ = Z.reshape(xx.shape)\n\nplt.figure(figsize=(8, 6))\nplt.contourf(xx, yy, Z, alpha=0.8, cmap='coolwarm')\nplt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='coolwarm', edgecolors='k', s=50, label='train')\nplt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='coolwarm', edgecolors='black', marker='x', s=80, label='test')\nplt.title('SVM з RBF kernel')\nplt.xlabel('x1')\nplt.ylabel('x2')\nplt.legend()\nplt.show()\n",
            "## 3. Параметр `C` і kernel trick\n\n`C` контролює компроміс між шириною відступу і кількістю помилок.\n",
            "for C in [0.1, 1.0, 10.0]:\n    model = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=C, gamma='scale'))\n    model.fit(X_train, y_train)\n    acc = accuracy_score(y_test, model.predict(X_test))\n    print(f'C={C}: accuracy={acc:.4f}')\n",
            "## Висновок\n\nSVM — це дуже потужна модель для задач класифікації.\n\nГоловні поняття: margin, support vectors, kernel trick, параметр `C`.\n\nДля складних нелінійних даних ядра дозволяють отримувати хорошу якість без ручної генерації нових ознак.\n",
        ],
    },
    'ml-5': {
        'cells': [
            "# Лабораторна 5. Кластеризація, PCA та навчання без вчителя\n\nУ цій роботі ми вивчаємо методи, де немає міток, а модель сама знаходить структуру в даних.\n\n## Основні поняття\n- кластери;\n- K-Means;\n- PCA;\n- silhouette score.\n\nУ навчанні без вчителя немає правильних відповідей у вигляді `y`.\n",
            "import numpy as np\nimport matplotlib.pyplot as plt\nfrom sklearn.datasets import make_blobs\n\nX, y_true = make_blobs(\n    n_samples=300,\n    centers=4,\n    cluster_std=0.8,\n    random_state=42\n)\n\nplt.figure(figsize=(7, 6))\nplt.scatter(X[:, 0], X[:, 1], s=40, alpha=0.8)\nplt.title('Синтетичні дані з 4 кластерами')\nplt.xlabel('Feature 1')\nplt.ylabel('Feature 2')\nplt.show()\n",
            "## 1. K-Means\n\nK-Means розбиває дані на `k` кластерів, мінімізуючи відстань до центрів кластерів.\n",
            "from sklearn.cluster import KMeans\nfrom sklearn.metrics import silhouette_score\n\nkmeans = KMeans(n_clusters=4, n_init=10, random_state=42)\nlabels = kmeans.fit_predict(X)\n\nsil = silhouette_score(X, labels)\nprint('Silhouette score:', round(sil, 4))\nprint('Центри кластерів:', kmeans.cluster_centers_)\n",
            "## 2. Візуалізація кластерів\n",
            "plt.figure(figsize=(7, 6))\nplt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=40, alpha=0.8)\nplt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, marker='X', c='red', label='centers')\nplt.title('Результат K-Means')\nplt.xlabel('Feature 1')\nplt.ylabel('Feature 2')\nplt.legend()\nplt.show()\n",
            "## 3. PCA — скорочення розмірності\n\nPCA шукає нові осі, які пояснюють основну дисперсію даних і дозволяють візуалізувати їх у 2D.\n",
            "from sklearn.decomposition import PCA\n\npca = PCA(n_components=2)\nX_pca = pca.fit_transform(X)\nprint('Пояснена дисперсія:', pca.explained_variance_ratio_)\nprint('Сума поясненої дисперсії:', pca.explained_variance_ratio_.sum())\n\nplt.figure(figsize=(7, 6))\nplt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', s=40, alpha=0.8)\nplt.title('PCA: 2D представлення кластерів')\nplt.xlabel('PC1')\nplt.ylabel('PC2')\nplt.show()\n",
            "## 4. DBSCAN як альтернатива K-Means\n",
            "from sklearn.cluster import DBSCAN\n\nmodel_db = DBSCAN(eps=0.8, min_samples=10)\nlabels_db = model_db.fit_predict(X)\nprint('Унікальні кластери DBSCAN:', np.unique(labels_db))\n\nplt.figure(figsize=(7, 6))\nplt.scatter(X[:, 0], X[:, 1], c=labels_db, cmap='Set1', s=40, alpha=0.8)\nplt.title('DBSCAN clustering')\nplt.xlabel('Feature 1')\nplt.ylabel('Feature 2')\nplt.show()\n",
            "## Висновок\n\nK-Means добре працює для компактних кластерів, DBSCAN корисний для шумних даних, а PCA допомагає візуалізувати дані в меншій розмірності.\n",
        ],
    },
}

for folder_name, spec in notebook_specs.items():
    path = base / folder_name / f'machine_learning_{folder_name.split("-")[-1]}.ipynb'
    nb = nbformat.v4.new_notebook(metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.11'}
    })
    for text in spec['cells']:
        if text.lstrip().startswith('#') or text.lstrip().startswith('##') or text.lstrip().startswith('>'):
            nb.cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(text))
    nb.cells[0].metadata = {}
    for i, cell in enumerate(nb.cells):
        if 'id' not in cell:
            cell['id'] = f'cell-{i}'
        if cell.cell_type == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
    with open(path, 'w', encoding='utf-8', newline='') as f:
        nbformat.write(nb, f, version=4)
    print(f'WROTE {path}')
