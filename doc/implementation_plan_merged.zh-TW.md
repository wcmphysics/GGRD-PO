# GGRD-PO 整合實作計畫

核准後以[英文版實作計畫](implementation_plan_MERGED.md)交付給實作 agent。本版與英文版採用同一套設計。交付 Python CLI、可重現的分組 wafer stress 回歸評估、可重新載入的 stack，以及 fixed 和 free 製程搜尋。以可重現的 pseudo-data 驗收。[AGENTS.md](../AGENTS.md) 定義專案與工作規則，[長表範例](data_example.md)定義原始資料格式，[CV 規格](stacking-regression-cv-spec.en.md)定義分割與評估。Meta-model 採用本文件 §5 的 simplex 約束。

## 1. 原計畫比較與設計決策

| 主題 | Gemini | GPT | 採用方式與原因 |
|---|---|---|---|
| 資料與特徵一致性 | 歷史資料與候選各自轉寬表。共用 `none`，且以數字 `0` 同時表示無 break 和不存在的轉場。 | 訓練、預測、搜尋共用製程型別與特徵函式，保留 padding、適用和觀測狀態。 | 採用共用轉換，保留真正記錄為 `0` 的值。補上未知紀錄與跨 group 重複歷史的檢查。 |
| 缺值 | 用 active 資料估計統計量，結構性缺省補零，無 active 資料時跨槽位合併。未完整定義合併後仍無觀測的情況，也缺少必須發出的警告。 | 分割內 fit median imputer，保留全缺欄位並發出警告。 | 採用 GPT 的標準前處理與警告。Gemini 的 active-only scaling 保留作後續實驗。 |
| 特徵與重要性 | 預設加入序列摘要與數值交互項，並在 final fit 後做欄位 permutation。各欄獨立打亂可破壞值與旗標的關係，也可能評估訓練資料。 | 基礎特徵較少，可選擇分組重訓 ablation。 | 標準設定執行一次轉場族群 ablation，使用相同留出群組。交互項留待分組評估。另保留 meta 權重圖。 |
| CV、模型、指標 | 有具體 preflight 與不同外層分割數的紀錄，預設五種 base models，但 fit 步驟又重建內部調參分割。 | 指定各層 fit 範圍、兩種 base、共用 base 預測矩陣。 | 第一版用兩種 base。直接使用 preflight 計畫。保留外層分割種類數與兩份計畫共通的逐輪分數及成對比較。 |
| Meta 與部署 | 使用 SSE 並把約束做成開關。fitted stack 也保存 OOF 與搜尋紀錄。 | MSE 加固定 simplex 約束，在全資料重新訓練並儲存有版本的 bundle。 | 採 MSE，讓正則化強度在不同訓練大小下可比。診斷與部署物件分開存。 |
| CLI 和輸出 | 用一份設定執行所有階段，可能隱含生成資料並共用輸出路徑。提供完整的分析圖。 | 分命令、分 schema、每次新目錄，但只保存排名結果。 | 分階段呼叫並保留 generator 入口，加入 Gemini 的探索、權重與搜尋收斂圖，也保存每筆已計分候選。 |
| 混合製程搜尋 | 以 Ax 或 SciPy differential evolution 處理混合變數，有些不合法組合用有限懲罰計分。 | 先確保結構合法，再搜尋可用數值。均勻抽 skeleton 會偏向較長序列。 | 先驗證合法性，小型有限網格完整列舉，其餘按可行長度分層抽樣。其他後端留待有基準結果後評估。 |
| 候選診斷 | 回報 base models 的預測差異，缺少附近的歷史群組數。 | 按結構比對不同群組，依工程尺度比較有觀測的數值，缺少模型分歧。 | 分開回報支持度與 base 分歧。單片 wafer 的預測區間留待後續。 |

原始文件供對照。[Gemini 計畫](Implementation_plan_GEMINI.md) · [GPT 計畫](implementation_plan_GPT.md)

## 2. 交付順序、CLI、設定

| 工作包 | 責任與驗收 |
|---|---|
| A. 契約與設定 | `src/config/`、共用資料契約、依賴清單。先發佈型別、YAML 欄位及介面。 |
| B. 資料與特徵 | `src/dataset/`、`src/feature/`。驗證長表、四種缺值狀態、歷史與候選特徵一致。 |
| C. 建模與部署 | `src/model/`、`src/trainer/`、`src/inference/`。可先用 fixtures。驗證各層隔離、指標與載入結果。 |
| D. 搜尋與支持度 | `src/optimize/` 和 `src/analysis/` 的支持度模組。先用假 predictor，通過 pin、預算及真值驗收後與 C 整合。 |
| E. 報表與整合 | `src/analysis/`、`src/visual/`、`src/main.py`。負責 ablation 與 CLI，執行 A–D 的 headless 整合。 |

CLI 調用領域模組，模組間透過既定介面與 fixtures 整合。依 `AGENTS.md` 執行程式變更核准、程式風格、reviewer subagents 與 commit 拆分。由負責人管理共用模組及 YAML。

```powershell
.\.venv\Scripts\python.exe src/main.py generate --config src/config/pseudo_data_config.yaml --headless
.\.venv\Scripts\python.exe src/main.py train --config src/config/config.yaml --headless
.\.venv\Scripts\python.exe src/main.py predict --config src/config/predict_demo.yaml --headless
.\.venv\Scripts\python.exe src/main.py optimize --config src/config/optimize_fixed_demo.yaml --headless
.\.venv\Scripts\python.exe src/main.py optimize --config src/config/optimize_free_demo.yaml --headless
```

- 保留原 generator 預設呼叫和 `main(["--config", pseudo_yaml, "--headless"]) -> Path`。新命令須帶 `--config`，依命令挑 schema，相對路徑以 repo root 為準。`train` 讀既有 CSV。`predict` 與 `optimize` 各自載入已存 bundle。
- 預設值只在 YAML。Pydantic 欄位必填、`extra="forbid"`，模型參數用型別及驗證限制。靜態範圍與跨欄位關係在 schema 檢查。實際 group 數、bundle 相容性等在持有資料的邊界檢查。錯誤包含實際值和期待值。generator 保有獨立 schema 與 YAML。
- 訓練設定依序涵蓋 `data`（CSV、參數單位、目標單位）、`features`（`N_step`）、`cv`、`models`、`meta`、`analysis` 和 `output`。Demo 用 `N_step=4`、外層 5 折重複 5 輪、內層 5 折、啟用才做的調參 3 折、root seed `42`、`mape_min_abs_y=0`，並啟用轉場 ablation。模型設定見 §4。第一版只處理末端 `measurement/stress`。合成資料的 target unit 是 `synthetic_stress_unit`。資料與搜尋領域的參數單位須相容。
- 預測需 bundle 目錄、request JSON 路徑及新輸出目錄。搜尋需 bundle 目錄、domain、search、objective、support 和新輸出目錄。由 generator 設定投影出合成領域。實際設備另提供自己的 catalog、單位、範圍與規則。以 bundle metadata 判定相容性。
- 提供含合成製程 request 的 `src/config/predict_demo.json`。Demo 訓練寫到 `output/train_demo`，三份載入模型的 YAML 都指向 `output/train_demo/model`，且各用不同輸出目錄。Fixed demo pin `active_count: 2`，第一槽為 `operation: deposition`、`material: TiN`。Free 不設 pins。
- 從 repo root 使用 `.venv`。實作時固定並記錄一組驗證過的 CPU 套件版本，包含 NumPy、pandas、SciPy、scikit-learn（shuffled `GroupKFold` 至少需 1.6）、joblib、Pydantic 2、PyYAML、Matplotlib、pytest。目前有 Python 3.14.7、scikit-learn 1.9.1，Matplotlib 待安裝與驗證。Headless 模式在匯入 pyplot 前選 Agg。
- 每次新命令使用尚不存在的輸出目錄。先在相鄰獨立暫存目錄寫出，成功後 rename 發佈。訓練的評估、分析和 bundle 一起發佈。錯誤帶階段、fold、模型或候選資訊。將生成的 `output/` 和暫存輸出排除於 Git。無結果用 JSON `null` 或 CSV 空格位。JSON 禁用 `NaN`、`Infinity`。

## 3. 資料與特徵

### 3.1. 共用介面

| 介面 | 契約 |
|---|---|
| `ProcessSequence` | 依序存一個以上 `DepositionStep` 或 `TreatmentStep`，另存長度 `len(steps) - 1` 的 `vacuum_breaks`，每個 bit 對應該步驟後的轉場。 |
| `DepositionStep`, `TreatmentStep` | Deposition 有 `operation`、`material`、`recipe`、`time`、`temperature`、`thickness`。Treatment 有 `operation`、`recipe`、`time`、`temperature`。歷史適用的數值可缺，recipe 以原標籤處理。 |
| `WaferSample` | 一片 wafer 一筆，含 `wafer_id`、`group`、`sequence`、有限的 target。保留所有重複 wafer。 |
| `TrainingBatch` | 對齊的 `X`、`y`、`groups`、`wafer_ids` 和原始 wafer 列位置。`take_positions(indices)` 一起切。 |
| `build_features(sequences, schema)` | 按 §3.3 產生順序固定的寬表，供各階段共用。 |
| `predict_sequences(bundle, sequences)` | 套用已存的特徵 schema，呼叫 §5.3 的共用預測函式。 |

Dataset 負責製程結構檢查。搜尋另依設備領域檢查參數完整性與限制。歷史資料可有缺值或超出搜尋領域的設定。

### 3.2. 讀取長表與探索

1. 讀非空 CSV。欄位為 `group,wafer_id,step,operation,parameter,value`。先作文字讀入，關閉預設 NA 轉型，保留 `NA` 標籤與前導零。拒絕重複、短少或陌生欄位，以及空 ID、空必要標籤、重複 `(wafer_id, step, operation, parameter)`。以 operation/parameter 白名單拒絕未知或多餘紀錄，錯誤附 wafer、step 和 parameter。
2. 每片 wafer 只屬一個 group，步驟從 1 連續編號。每個製程步驟只能有一種 operation 及同一 source step 的轉場。Deposition 要有 material、recipe。Treatment 要有 recipe。適用數值缺少對應紀錄就保留缺值。明填空白、非數字、`NaN` 或無窮大的數值列無效。Treatment 可以是第一步。
3. 唯一一筆 `measurement/stress` 緊接製程，有限值做 `y`。每個製程 source step 恰一筆二元轉場，量測步驟本身無轉場。保留製程間轉場。最後一段到量測驗證為 `1` 後剔除。獨立 generator 仍可接受其他 generator 設定，端到端範例遵循此資料契約。
4. Canonicalize 後依 `wafer_id` 字典序排列，才建立列位置。同 group 的完整歷史與缺值狀態必相同。跨 group 的相同歷史列入報表，保留原 group ID。若相同歷史橫跨 group，解讀 CV 時要區分新 group 與全新歷史。
5. 產生 `exploration/summary.json`、`exploration/wafers.csv`（`row_id`、`group_id`、`target_stress`、`active_count`）及 `exploration/groups.csv`（`group_id`、`n_wafers`）。摘要記錄原始列數、wafer/group 數、重複歷史和各 operation/parameter 的缺值數及適用母數。繪製 stress、group 大小和步數分布。探索輸出作描述用途，實驗設定在評估前固定。

### 3.3. 轉寬表與分割內前處理

槽位從 1 到 `N_step`。超出容量直接報錯。每個槽位按順序輸出 `step_{i}_active`、`step_{i}_operation`、`step_{i}_material`、`step_{i}_recipe`、`step_{i}_vacuum_break_after`，以及 `time`、`temperature`、`thickness` 各自的數值、`_applicable`、`_observed` 三欄，均使用步驟前綴。旗標是整數 0/1，原始寬表欄序在各次呼叫與各折固定。

| 數值狀態 | Active | Applicable | Observed | 原始數值欄 |
|---|---:|---:|---:|---|
| 適用且有記錄 | 1 | 1 | 1 | 實際值，可為 `0` |
| 適用但省略 | 1 | 1 | 0 | `NaN` |
| 步驟存在但欄位不適用 | 1 | 0 | 0 | `NaN` |
| 步驟不存在 | 0 | 0 | 0 | `NaN` |

兩種製程皆適用 `time`、`temperature`，只有 deposition 適用 `thickness`。Active 槽位使用實際 operation、recipe 和 deposition material。Treatment material 及最後一道製程後的轉場填 `<not_applicable>`。真正的內部轉場分別填字串 `"0"`、`"1"`。保留上述 sentinel 名稱給系統使用。例如兩步歷史放進三槽表時，第三槽四個類別欄都填 `<padding>`，三個數值填 `NaN`，active/applicable/observed 旗標都為 0。

在每次 base fit 的允許訓練子集 fit column transformer。`SimpleImputer(strategy="median", keep_empty_features=True)` 用同槽位有觀測的適用數值估計 median。轉換時所有 `NaN` 狀態都補該槽位 median。若該欄訓練全缺，保留欄位，僅將缺值補零。既有值含零及只在 holdout 出現的值仍須保留到 scaling 前。只對 Ridge 的補值後數值 fit `StandardScaler`。旗標原樣通過。`OneHotEncoder(handle_unknown="ignore", sparse_output=False)` 用允許資料 fit。各折 one-hot 後寬度可以不同，各自 pipeline 固定自身結果順序並檢查數值有限。衍生摘要及交互項留待後續。新增時若依賴補值，須使用同折補值好的 active 參數並登記來源特徵族群。

**必須發出訓練警告。** 每次 base fit 檢查該次允許訓練的數值欄。如果任一欄全為 `NaN`，以 `WARNING` 發出 `ALL_MISSING_NUMERIC_FEATURES`，包含 base、分析 variant、`outer` 或 `final` 階段、適用的輪次與折號、訓練筆數和受影響欄名。區分 `applicable_but_unrecorded` 和 `no_applicable_rows`（包括整槽 padding），兩者都須警告。訊息載明欄位保留、缺值在縮放前補 0、fit 繼續。Trainer 在實際 preflight 搜尋訓練索引上每 base、每搜尋折警告一次，因第一版 grid 只改 estimator 參數。Winner 在完整允許子集 refit 時另檢查。涵蓋直接 OOF、搜尋及 full refit，包括 final。Holdout 和 inference transform 不觸發訓練警告。

將 group、wafer ID、位置、末端應力與轉場、合成真值留在模型特徵之外。對外用 `wafer_id` 作 `row_id`。支持度使用補值前的 canonical 觀測。

## 4. 分組評估和調參

1. **Preflight。** 事先建立所有重複 outer `GroupKFold`、各 outer train 的 inner plan、final inner plan 和啟用的搜尋 plan。設定 `shuffle=True`。`SeedSequence` 以 root seed 和固定階段/輪次/折/模型整數識別衍生 seeds。Final 另用識別。每個 base 的 estimator seed 跨折及 ablation 固定。逐個完整分割驗證群組互斥、每 group/列 holdout 恰一次、實際群組數和每模型的最小列數。不可行在任何 fit 前報錯。統計忽略折順序的不同外層分割數。
2. **保持索引範圍。** Outer 索引指向全資料。Inner、search 只指向對應同序的子集。保留子集到原始列位置的映射以供稽核。Fitter 使用 preflight 的同一批 plans。Group 和 ID 是 metadata。Base 矩陣順序及欄名固定。
3. **建立新 pipeline。** 預設依序為 `ridge` 與 `random_forest`。Demo Ridge `alpha=1.0`，Random Forest `n_estimators=100`、`min_samples_leaf=3`、`n_jobs=1`。YAML 參數和 grid 只允許註冊的模型參數，並定義型別。SVR、Extra Trees、HistGradientBoosting 和 early stopping 留待後續。兩種模型可先驗證介面並減少重複訓練成本。
4. **選用的 base 調參。** 預設關閉。啟用時在每個 `fit_fresh_base` 的允許子集上，將該子集的 preflight 分割交給 `GridSearchCV`。搜尋整個 pipeline，設定 `scoring="neg_mean_absolute_error"`、`refit=True`、`error_score="raise"`、`n_jobs=1`。以搜尋折 MAE 的未加權平均排序，同分取順序第一個。用已 refit 的 `best_estimator_`。小型 fixture 用 Ridge `alpha: [0.1, 1.0, 10.0]`。各 outer inner train、完整 outer refit、final inner train 和完整 final refit 都獨立搜尋，winner 可以不同。
5. **訓練一套 stack。** 建立 `(n_train, n_base)` 的 `Z_oof` 及寫入次數。每 inner fit 用 `inner_train` 訓練/調參，預測 `inner_holdout`。依 local index 和 base 順序寫入，檢查每格恰有一個有限值。用 `Z_oof` 和對齊的 targets fit meta。用當次傳入的全部訓練資料重 fit 或調參各 base，沿用 OOF-trained meta。診斷與 fitted predictor 分開。
6. **評估各 outer fold。** `fit_stack` 只接收 `outer_train`。對 `outer_test` 產生一份按序 base 矩陣，按個別欄、按列等權平均及 meta 計算 `base:<name>`、`equal_mean`、`stack`。確認完整有限後再用測試標籤評分。報告相同留出列的比較，部署維持預定 stack。
7. **全資料部署訓練。** 評估後用獨立的 final inner plan 產生全新 OOF，fit 新 meta，並用全資料 refit/調參 base。儲存完整特徵的 stack。外層分數對應外層訓練規模，這套完整資料模型在本流程沒有獨立測試分數。

執行 [CV 規格 §9](stacking-regression-cv-spec.en.md#9-acceptance-tests-for-the-implementation)。在固定 split 和 seeds 下，修改 inner holdout target 不可改變該 base fit 的 OOF 或參數，修改 outer test target 不可改變該折搜尋、fit 或預測。預設 25 次外層 stack fit 加一個 final。未調參及 ablation 前每 base 156 次 fit。啟用調參後，各 fit 情境使用 `grid_size × search_folds + 1` 次底層 fit。

## 5. Meta、評估與部署

### 5.1. Meta-model

使用原始目標單位的 OOF 預測、零截距、不縮放 meta 特徵。在權重非負且總和為 1 的條件下，以 SciPy SLSQP 從等權開始，最小化 `mean((Z @ w - y)**2) + alpha * sum(w**2)`。提供梯度 `2 * Z.T @ (Z @ w - y) / n + 2 * alpha * w`。`alpha` 越大越偏向等權。Demo 用 `alpha=0.01`、`max_iterations=500`、`solver_tolerance=1e-9`、`constraint_tolerance=1e-8`。檢查成功、權重/目標有限、滿足約束且目標不劣於起始可行解。只為容許誤差內的偏移截斷、正規化並重驗。出錯附 fit 情境。測試每筆 stack 落在 base 預測範圍內。

### 5.2. 評估與輸出

- 每輪合併所有留出 wafer 再算 MAE、RMSE、MAPE。以 MAE 為主。RMSE 是合併後平方誤差均值的平方根。各候選共用 `abs(y_true) > mape_min_abs_y` 遮罩，MAPE 乘 100。紀錄包含及排除筆數，無合格筆時為 null。MAE/RMSE 用所有留出列。每 wafer 權重相同，因此較大的 group 貢獻較多。大於零的 MAPE 門檻使用目標單位，在評估前固定。
- 跨輪算每輪分數的平均和樣本標準差。每個 base 及等權平均對 stack 做 `baseline_metric - stack_metric`，正值有利於 stack。MAPE 差以百分點表示。報告有效輪數、總輪數及正差輪數。只有一個有效值時標準差為 null，沒有則平均也為 null。重複輪次共享 wafer，報表描述分割敏感度。

| 訓練輸出 | 內容 |
|---|---|
| `manifest.json`、`splits.jsonl` | 資料與設定 hash、生效設定、版本、base 順序、特徵 schema、ID 規則、seeds、不同外層分割數。逐 plan 記父階段、repeat/fold/final、inner/search 情境和 row/group 成員及數量。 |
| `outer_predictions.csv` | `repeat_id`、`outer_fold_id`、`row_id`、`group_id`、`candidate_id`、`y_true`、`y_pred`。主鍵為 `(repeat_id, row_id, candidate_id)`。 |
| `repeat_metrics.csv`、`metrics_summary.csv` | 每輪指標、`n_scored`、MAPE 包含排除數。跨輪按候選/指標摘要 `n_repeats`、`n_valid_repeats`、`mean`、`sample_sd`。 |
| `paired_deltas.csv`、`paired_summary.csv` | `repeat_id`、`baseline_id`、`metric`、`delta`。摘要 `mean_delta`、`sample_sd_delta`、`n_positive`、`n_valid_repeats`、`n_repeats`。 |
| `search_trials.jsonl` | 啟用調參時輸出。包括 fit、分析 variant、base、seed、分割參照、各組參數及評分、winner 和其搜尋折 MAE 平均。 |
| `analysis/meta_weights.csv` | 外層及 final 每個 meta/base 的組合係數，附 fit/variant 識別。 |

### 5.3. Bundle 和預測

- 儲存 `model/bundle.joblib` 和機器可讀 metadata。記錄格式版本、環境相容性及檔案 hash。Bundle 包含輸入欄名、順序與型別、schema 版本、單位、已 fit base 與參數、final meta 權重、生效設定、來源 fingerprint、§7 訓練參照。OOF 和搜尋紀錄在 bundle 外。反序列化前檢查版本、相容性、hash，只載入受信 bundle，因 joblib 可執行程式碼。載入後驗證內容契約。
- `predict_base_matrix(fitted_stack, X)` 檢查輸入 schema 並回傳附有順序及欄名的有限矩陣。`predict_meta(fitted_stack, Z)` 驗證名稱、形狀和有限值，再回傳有限預測。`predict_stack` 組合兩者。公開序列 API 先呼叫共用 `build_features`。搜尋使用同一次預測的 base 矩陣做分歧診斷。
- 預測接收 JSON array，元素為 `{request_id, sequence: {steps, vacuum_breaks}}`。ID 非空且唯一，適用數值可為 `null`，有填則須有限。驗證 canonical schema 和容量。按輸入順序輸出 `request_id,predicted_stress,target_unit`。預測只需特徵。驗收時重新載入與原物件的預測絕對誤差在 `1e-10` 內。

## 6. Fixed 和 free 製程搜尋

### 6.1. 搜尋領域、pins 和合法性

- `SearchDomain` 定義操作、材料/recipe 配對、treatment recipes、各參數單位與範圍、選用網格、內部轉場 bits、長度、操作數量限制。合成 adapter 從 generator catalog 取所需欄位，含 `min_depositions`、`max_treatments`。長度扣除量測，數值用含端點的整數網格。Treatment 的 canonical label 是記錄下來的 recipe。需要 type 的 synthetic oracle 驗證 recipe 到 type 唯一。公式和係數不傳入訓練或搜尋。
- `N_step` 是特徵容量。`N_step_search` 是本次搜尋長度上限，不得大於 `N_step`，也要遵守領域長度限制。Active 槽位連續從最前面開始。Canonical 序列只含 active 步與內部轉場。領域允許時，第一步可以是 treatment。
- Fixed 至少有一個 pin，可 pin 精確 `active_count`，以及槽位 `1..N_step_search` 的 `active`、`operation`、`material`、`recipe`、相容的數值與 `vacuum_break_after`。Free 的 pins 為空。Pin 製程欄位代表存在相容步驟。Pin 轉場須有後續 active 步。Inactive 步之後皆 inactive。數值 pins 要有限、在界內，有網格時須落於網格。矛盾或無可行解在呼叫 predictor 前報錯。候選適用的數值需完整有限，先過所有硬限制再評分。兩模式共用引擎。

### 6.2. 列舉與抽樣

1. 各可行長度按 canonical order 深度優先建立 skeleton。包含操作序列、配對、轉場。枝節不可能滿足 pins 或硬限制時剪枝。逐 skeleton 驗證 numerical pins 相容性。超過 `max_skeletons` 在 inference 前報錯。Demo 為 `50000`。
2. Pin 或上下界相同各算一個數值選項。有網格的參數以從下界起算的 lattice index 表示。用 decimal/rational 算術確認成員、端點和基數，避免浮點誤差多算或少算端點。對離散長度加總各 skeleton 的選項乘積，計數上限 `max_candidates + 1`。全領域離散且總數在 `max_candidates` 內便依 canonical order 列舉全部。完全 pinned 的合法候選評一次。停止原因 `finite_space_exhausted`。`max_attempts` 只限制抽樣。
3. 其餘情況按可行長度從小到大輪替。各長度的 skeleton 用 seeded RNG 洗牌走完再洗牌。每次在相容網格或區間獨立均勻抽未 pin 的欄位。以步驟、參數、轉場構成 canonical key 去重，保留連續值精度。重複項只耗一次 draw。若某離散長度已評分數達已知基數，從輪替移除。現行合成 catalog 的二、三、四步 skeleton 各為 90、1,340、17,800。跨全部 skeleton 均勻抽樣會把約 93% 嘗試分配給四步。
4. 達 `max_candidates` 個唯一已計分序列停 `budget_reached`，否則達 `max_attempts` 個 draw 停 `attempt_limit`。少於 `top_k` 時返回所有可用排名。無可行或已計分候選則報錯。`max_skeletons`、`max_candidates`、`max_attempts`、`batch_size`、`top_k` 皆須為正。Demo `seed=42`、`max_candidates=2048`、`max_attempts=10240`、`batch_size=256`、`top_k=10`。允許批次推論，保持候選與 trial 原順序。排名依 `(objective, canonical_key)` 遞增。

### 6.3. 目標和 trial 產物

```text
stress_loss = ((predicted_stress - target_stress) / stress_scale)**2
objective = stress_weight * stress_loss
          + cost_weight * process_cost
          + penalty_weight * soft_penalty
```

- 目標須有限且使用 bundle 的目標單位，`stress_scale` 有限且正，權重有限非負且至少一項為正。Demo 目標 `0.3`、尺度 `1.0`、權重 `(1.0, 0.0, 0.0)`。第一版 `steps_fraction` 成本為 active 步數除以領域長度上限，分母不隨 caps/pins 改變，方便比較同領域 fixed/free。`vacuum_break_fraction` 軟懲罰為內部 break 數除以內部轉場數，單步為零。這是合成偏好。權重正值須搭配受支援規則。各項與總分檢查有限。實際設備另定成本和物理規則。
- `optimization_trials.jsonl` 按評估順序為每個唯一已計分候選寫一筆。包括 trial index、canonical key、序列、長度、預測和單位、目標、原始與加權項、objective、目前最佳總分及有序 base 預測。`optimization.json` 記模式、pins、領域與 bundle fingerprints、有序 base 名稱、生效的搜尋、objective 與支持度設定（含規則、權重與尺度）、全部及各長度嘗試/計分數、去重數、停止原因、按 trial index 對照的 top 結果。每個排名附 §7 支持度與 `base_min`、`base_max`、`base_range`。完整列舉的嘗試數等於計分數。達 draw 限制而未用完計分預算，回報短缺。
- 用已寫出的資料產生摘要及目前最佳分數曲線。結果是設定目標、限制和預算下找到的最佳候選。已訓練模型的合成驗收，在搜尋後才用 generator oracle 查看 latent stress。Latent stress 不含量測噪音、截斷與 outliers。現行 oracle 對順序、內部 breaks、deposition time 和部分 recipe 變化不敏感。用對順序或轉場敏感的獨立假 predictor、小型精確 fixture 驗收搜尋。實際製程建議需 wafer 驗證。

## 7. 資料支持度與模型分歧

Bundle 對每個訓練 group 保留一份未補值的 canonical history。若在外層 fold 做診斷，只用該 fold 的訓練群組。支持度依工程尺度計算。

1. 結構簽章含 active 長度、逐步 operation/material/recipe 和內部轉場 bits，排除末端量測與轉場。計算相符的不同 group 數 `exact_structure_groups`。零相符回報 `unseen_structure`。
2. 對相符 group，比對雙方都有觀測且適用的數值座標。Coverage 為可比座標數除以有正工程尺度的適用座標數。合成資料尺度取領域範圍，排除固定值座標。無尺度座標、無可比觀測或 coverage 低於 `min_coverage` 時不算距離。預設門檻 `0.75`。
3. 對合格參照算 `mean(abs(candidate - reference) / scale)`，回報 `comparable_groups`、`nearest_distance`、`nearest_coverage`、`within_radius_groups`，計入距離 `<= radius` 的群組。半徑須有限非負，coverage 門檻介於 0 和 1，含端點。預設 `radius=0.25`。近距同分取較高 coverage 再按 canonical group 順序。有合格參照為 `comparable`。結構相符卻都算不出距離為 `insufficient_numeric_overlap`。距離不可用時，nearest distance/coverage 為 null，comparable/within-radius groups 為 0。
4. 支持度和 base 分歧各自回報，和 objective、feasibility 分開使用。多片 replicate 只計一個 group。Base range 小不能證明有歷史支持，也不能證明 stress 準確。單片預測區間、Gaussian Process 和 conformal calibration 留待後續。

## 8. 特徵重要性和圖表

- 標準設定做內部轉場族群 ablation，移除 `step_{i}_vacuum_break_after` 及所有衍生欄。使用完全相同的 outer、inner、選用的調參 plans 和 seeds。重用完整模型的 outer 預測，只重新訓練移除轉場後的 preprocessing、bases 和 meta。部署只存完整版。拒絕移除所有特徵的設定。可在 YAML 關閉以加速。
- `analysis/ablation_repeat_metrics.csv` 寫 repeat、family、完整與移除後 MAE，以及 `delta = mae_ablated - mae_full`。`analysis/ablation_summary.csv` 寫平均、樣本標準差、總輪數與有效輪數。正值表示移除後誤差增加，代表在受測流程中的預測貢獻。當前生成真值與內部轉場無關，合成驗收不要求正差。Meta 權重另報。標準 ablation 額外 25 次 outer stack fit，未調參時每 base 增加 150 次 fit。
- 由 stage 暫存目錄內完成的資料輸出繪製 PNG。探索畫 stress、group 大小、步數分布。建模畫標有輪次的 held-out parity（demo 第一輪）、paired MAE、final meta 權重與啟用的 ablation。搜尋畫目前最佳目標值、目標差及支持度。儲存後關閉。Demo/test 使用 headless 模式。

## 9. 驗收與實作交接

| 驗收項目 | 證據 |
|---|---|
| Generator | 原有測試通過。保留預設入口和回傳 `Path` 的原引數列表呼叫。測試輸出使用暫存位置。 |
| Parser 與特徵 | CSV 洗牌後 canonical record 相同。測試 `NA`、前導零、漏步、重複與多餘紀錄、錯誤轉場/量測、跨 group 重複、組內歷史衝突。涵蓋四種缺值狀態、實際零、兩種內部轉場、padding 全欄及歷史/request/候選同特徵。 |
| 前處理和警告 | 用 spy 驗證 imputer、encoder、scaler 的 fit 範圍。以 `caplog` 測試兩種 `ALL_MISSING_NUMERIC_FEATURES`，含直接 OOF、啟用的搜尋折與完整 refit（含 final）。核對情境、每搜尋折/模型一次、欄位保留、旗標不變。有值的 holdout 照常保留，警告仍發出。有訓練值的欄位不可在警告中。 |
| CV 與指標 | 執行規格 §9，包括 fresh state、無效/缺 group、fit 前不可行、local/global 對齊、一次 OOF/留出覆蓋、標籤擾動、重現、成對比較、不等折、單輪與 MAPE 針對零、近零、負值的情況。從輸出重算指標。現行兩 base demo 有 5,580 筆 outer predictions 和 20 筆 per-repeat metrics。 |
| Meta 與 bundle | 驗證非負、和為 1、零截距、預測落在 base range、求解失敗。驗證全新 final OOF 和全資料 refit、載入預測同序同值、拒絕不相容 bundle/schema。 |
| 搜尋與支持度 | 驗證 pins、矛盾及不可行、完整合法候選、網格上下界、精確小網格、按長度抽樣、預算、去重、同分、trial 與摘要一致。驗證支持度各狀態、coverage cutoff、群組去重和排除補值。獨立 fixture 驗證精確搜尋。已 fit 模型合成驗收在搜尋後稽核 oracle，不設最低表現要求。 |
| 分析與端到端 | Headless 跑 generate → train → reload/predict → fixed optimize 和 free optimize。確認探索、各輸出、trial/曲線一致與重現性。Ablation 移除全部族群欄並重用分割，另跑小調參 fixture。驗證 stage 發佈前失敗不會留下已完成輸出目錄。 |

從 repo root 執行 `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q src/test`。Windows 預設臨時路徑無法使用時，傳入 Git 忽略目錄下尚未使用的 `--basetemp`。每個工作包交接實作路徑、實際設定和命令、測試結果和未驗證的假設。報告真實模型比較，無需達到 stacking 勝出門檻。
