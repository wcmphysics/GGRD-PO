# GGRD-PO 程式實作計畫

本文件是[英文實作計畫](implementation_plan_GPT.md)的繁體中文版，供實作 agents 使用。交付範圍是 Python CLI、分組交叉驗證、可載入的回歸 stack、固定與自由製程搜尋、資料支持度和分析報表。以現有 pseudo-data 建立可重現的端到端驗收。Gaussian Process、conformal prediction 和單片 wafer 預測區間留待後續。

## 1. 依據、交付順序與責任

- [AGENTS.md](../AGENTS.md) 定義專案需求、模組分工和工作規則。[資料範例](data_example.md) 定義原始長表。[英文 CV 規格](stacking-regression-cv-spec.en.md) 定義分組、OOF、調參、指標與輸出。以本計畫補足 repo 專屬介面。CV 規格中的一般 Ridge meta-model 是範例，本專案使用第 5 節的受約束解法。
- 目前 `src/main.py` 只執行生成器。保留生成器、現有 YAML、CLI 行為與測試。基準資料有 100 個製程群組、279 片 wafer、4,676 列原始紀錄，為合成資料的驗收基準。生成器不作為正式預測器。
- 各階段按下表交付。A 先確定公開型別與設定，接著 B、C 可分開開工。D 可先用假 predictor 開工。共享檔案由 A 維護，E 負責最後接合。正式修改程式前按 `AGENTS.md` 提出改動範圍。每個有重要程式變更的階段由 reviewer agent 檢查、執行測試與回報，最多三輪。不要提交生成 CSV、模型、圖表或 agents 的工作紀錄。

| 工作包 | 主責與產出 | 依賴與合併門檻 |
|---|---|---|
| A. 契約與設定 | `src/config/`、共同資料與模型介面、依賴清單 | 先發佈型別、欄位及設定；Pydantic 錯誤案例通過 |
| B. 資料與特徵 | `src/dataset/`、`src/feature/` | A；長表解析、缺值狀態、歷史與候選特徵一致 |
| C. 建模與部署 | `src/model/`、`src/trainer/`、`src/inference/` | A；可先用 fixture 驗證 CV，再接 B；洩漏測試、評分重算、bundle 載入一致 |
| D. 搜尋與支持度 | `src/optimize/`、`src/analysis/` 的 support 模組 | A；先用假 predictor，接合時使用 B/C 的公開介面；fixed/free、pin、oracle 測試通過 |
| E. 報表與整合 | `src/analysis/` 的特徵分析、`src/visual/`、`src/main.py` | B/C/D；用實際生成資料跑完整 headless 流程 |

新函式補型別與 docstring，單行最多 120 字元，函式複雜度與命名遵循 `AGENTS.md`。用 Conventional Commits，照工作包拆分大型變更，避免多個 agents 同時修改主程式、共同 YAML 與 manifest。

## 2. 執行方式與設定

保留 `main(["--config", pseudo_yaml, "--headless"]) -> Path`，並新增 `generate` 作為執行同一生成流程的明確子命令。以下指令均從 repo root 執行。新指令的 `--config` 必填，由子命令選擇對應的設定 schema。

```powershell
.\.venv\Scripts\python.exe src/main.py generate --config src/config/pseudo_data_config.yaml --headless
.\.venv\Scripts\python.exe src/main.py train --config src/config/config.yaml --headless
.\.venv\Scripts\python.exe src/main.py predict --config src/config/predict_demo.yaml --headless
.\.venv\Scripts\python.exe src/main.py optimize --config src/config/optimize_demo.yaml --headless
```

- `generate` 是寫入生成 CSV 的明確入口。`train` 只讀指定 CSV，完成驗證、外層評估、最終重訓和輸出。`predict` 和 `optimize` 只載入既有 bundle，不重新訓練。設定中的相對路徑以 repo root 解讀。測試一律 `--headless`。
- 在 YAML 放預設值，Pydantic 定義必要欄位與型別，拒絕額外欄位與錯誤設定。用 stage 專屬 schema。train 需要 `data`、`features`、`cv`、`models`、`meta`、`analysis`、`output`；predict 需要 bundle、請求 JSON、輸出位置；optimize 需要 bundle、domain、search、objective、support、輸出位置。設定錯誤報欄位、實際值、期待值。只有 group 數、跨欄位對合等依賴資料或執行狀態的條件在相應邊界驗證。
- 合成預設的目標單位寫 `synthetic_stress_unit`。預設可容納 4 個**有效製程步驟**，即現行生成器 `total_steps_max - 1`。所有演算法參數在 YAML 設定，CV 預設外層 5 折 × 5 輪、內層 5 折、種子 42。調參和特徵消融預設關閉。啟用調參時預設搜尋 3 折。數值與演算法預設值集中在設定檔。
- 記錄 repo 現用的 Python 3.14，並以版本清單鎖定通過驗收的 NumPy、pandas、SciPy、scikit-learn（至少 1.6）、joblib、Pydantic 2、PyYAML、Matplotlib 和 pytest。現有環境已有除 Matplotlib 外的上述套件。第一版模型與搜尋均走 CPU。`--headless` 在匯入 pyplot 前使用 Agg。
- 每個 train、predict、optimize 使用明確設定的新輸出目錄。目錄已存在就報錯，避免新舊產物混用。先寫同一父目錄下的暫存 run，完整成功再移到目的地。train 產物包含評估和最終 bundle，以完整 run 為交付單位。失敗回報階段、fold、model 或候選；不得發佈部分結果為成功。產物目錄加入 git ignore。

## 3. 共用製程與資料契約

### 3.1 型別與依賴方向

| 公開契約 | 欄位或行為 |
|---|---|
| `ProcessSequence` | 有序的非空 `steps`，每步是 `DepositionStep` 或 `TreatmentStep`。另存 `vacuum_breaks`，長度為步數減一。第一個 bit 表示第 1 到第 2 道製程的轉場。 |
| `DepositionStep` | `operation=deposition`、`material`、`recipe`、`time`、`temperature`、`thickness`。歷史輸入允許數值欄位缺漏。 |
| `TreatmentStep` | `operation=treatment`、`recipe`、`time`、`temperature`。不從 recipe 名稱猜出 treatment type。 |
| `WaferSample` | `wafer_id`、`group`、`sequence`、有限數值 `target`。保留一片一筆及同組的所有量測。 |
| `TrainingBatch` | 對齊的 `X`、`y`、`groups`、`wafer_ids`、原始列位置。`take_positions(indices)` 一次切所有欄位。 |
| `build_features(sequences, schema)` | 純轉換。依原列順序回傳固定欄名與欄順序的 DataFrame。只接收 `ProcessSequence`，供訓練、推論與搜尋共用。 |
| `predict_sequences(bundle, sequences)` | 使用 bundle 的特徵規格和已 fit pipelines，依請求順序回傳原始 stress 單位的有限數值預測。 |

將 process 型別和長表 adapter 放在 `dataset`。模型和 optimizer 都依賴它，`dataset` 不反向依賴模型。候選完整性與設備範圍由 `optimize` 驗證，歷史資料的結構規則與之分開。

### 3.2 長表到每片 wafer

1. 讀入 `group,wafer_id,step,operation,parameter,value` 六欄。以字串讀取保留識別碼與 recipe 字面值，例如 `NA`，再根據 operation/parameter 解析值。禁止重複 `(wafer_id, step, operation, parameter)`。step 是從 1 開始的整數，按 step 排序，製程步驟須連續。每個有效步驟只有一種 process operation，可另外有同 step 的 transition 列。
2. 每片 wafer 恰屬一組，有一筆 `measurement/stress`，在全部製程後的下一個 step。它只作為 `y`。每道後面仍有製程的步驟需要恰一筆二元 `vacuum_break`，保留 `0` 與 `1` 的區別。量測前的最後一段轉場依目前契約驗證為 `1`，再排除。部分快速測試應覆蓋末段只作資料驗證、不進模型的規則。
3. `material` 與 `recipe` 等結構欄位需非空，數值可因原始參數列省略而缺失。存在但無法解析為有限數值的欄位報錯。歷史載入解析結構與型別，設備及 synthetic bounds 不在此強制。允許 treatment 開頭。未知欄位或操作報出對應 wafer、step、parameter。預測請求使用 canonical JSON，沒有終端量測列。
4. 以 `wafer_id` 字串排序，將同組歷史轉為 canonical 後比對，包含缺值位置，若不同報錯。不同 group 若有完全相同的 canonical 序列，在資料摘要回報，不自動重分組。CV 的意義是留出所宣告的群組。若實際資料把同一條歷史分配給不同 group，應先釐清要衡量新 group 還是完全未見的製程。

### 3.3 轉寬表與缺值狀態

每片 wafer 對應一列特徵，製程槽位上限 `N_step` 由設定提供。槽位編號為 `1..N_step`。每個槽位 `i` 依序輸出 `step_{i}_active`、`step_{i}_operation`、`step_{i}_material`、`step_{i}_recipe`、`step_{i}_vacuum_break_after`，再依序輸出 `time`、`temperature`、`thickness` 三組欄位。每組由數值欄、`_applicable` 及 `_observed` 組成，皆使用 `step_{i}_` 前綴。狀態欄為整數 `0` 或 `1`。即使某一折沒有出現特定操作或步數，原始寬表的欄名與順序仍固定。製程超出容量時報錯。

下表的數值欄指無狀態的轉寬表輸出，模型前處理尚未套用。

| 狀態 | 槽位啟用 | 數值欄適用 | 已記錄實值 | 寬表數值 |
|---|---:|---:|---:|---|
| 有這一步，欄位適用且有紀錄 | 1 | 1 | 1 | 紀錄值 |
| 有這一步，欄位適用但缺漏 | 1 | 1 | 0 | `NaN` |
| 有這一步，但欄位不適用 | 1 | 0 | 0 | `NaN` |
| 整個步驟不存在 | 0 | 0 | 0 | `NaN` |

有效的 deposition 和 treatment 都適用 time 與 temperature。Thickness 只適用於 deposition。有效槽位的 operation 和 recipe 用實際類別，deposition 的 material 也用實際類別，treatment 的 material 則填 `<not_applicable>`。兩道製程間的轉場用字串 `"0"` 或 `"1"`。有效步驟後面沒有下一道製程時，其轉場欄填 `<not_applicable>`。未啟用槽位的**四個類別欄**一律填 `<padding>`。這兩個標記是保留字，來源資料中的 material 或 recipe 若與其相同，應報錯。

例如容量為 3，某片 wafer 只有兩道製程。第一道是缺少 temperature 的 deposition，第二道是 treatment，兩道之間的轉場值為 `0`。下表只列部分寬表欄位。

| 槽位 | 啟用 | 操作 | 材料 | Recipe | 步驟後轉場 | 數值欄範例 | 值 | 適用 | 已記錄 |
|---|---:|---|---|---|---|---|---|---:|---:|
| 1 | 1 | `deposition` | `TiN` | `TiN_recipe_v1` | `"0"` | temperature | `NaN` | 1 | 0 |
| 2 | 1 | `treatment` | `<not_applicable>` | `anneal_v1` | `<not_applicable>` | thickness | `NaN` | 0 | 0 |
| 3 | 0 | `<padding>` | `<padding>` | `<padding>` | `<padding>` | time（temperature 和 thickness 也相同） | `NaN` | 0 | 0 |

轉寬表本身不估計填值。每個 base pipeline 只用**該次允許的訓練資料**估計各數值欄的中位數。在 transform 階段，三種 `NaN` 都用當次訓練折的該欄中位數補上。若該欄在這次 fit 全缺，使用 `keep_empty_features=True` 保留欄位，只在缺值的位置補 0。保留所有紀錄值（包含實際記錄的 0），狀態旗標原樣傳遞，不縮放。類別編碼也只在同一訓練子集 fit，使用 `OneHotEncoder(handle_unknown="ignore")`。即使訓練時未見某個標記而沒有對應的 one-hot 欄，狀態旗標仍要保留。Ridge 在補值後再對數值欄 fit scaler，Random Forest 不縮放。留出資料和推論都套用已 fit 的轉換。 [SimpleImputer 文件](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html)

**訓練時必須發出警告。** 在 fit 前處理前，只檢查當次允許的訓練子集，以及該 base pipeline 使用的數值欄。只要有一欄全部是 `NaN`，就發出可見的 `logging.WARNING`，警告代碼為 `ALL_MISSING_NUMERIC_FEATURES`。記錄 base model 名稱、階段（外層評估或最終訓練）、適用的輪次與 fold ID、訓練筆數，以及受影響的欄名。對各欄說明是「有適用的資料列，但完全沒有紀錄值」，還是「訓練資料中沒有任何適用列」，例如整個槽位都沒有啟用。**兩種情況都要發出警告**。警告要說明欄位會保留，缺值在縮放前補 0，訓練繼續。

每次 inner OOF fit、每個調參訓練折，以及每次完整 base 重訓都要檢查，包含最終訓練。若網格搜尋的各組候選參數共用同一組訓練列與數值欄，可按 base model 和搜尋折各記一次。勝出模型用完整訓練子集重訓時，另外檢查一次。判定只使用訓練資料。將已 fit 的 pipeline 套用到留出資料或新輸入時，不會觸發這則訓練警告。

模型特徵排除 `group`、`wafer_id`、原始列位置、末端量測及轉場、生成器真值和未來資訊。`wafer_id` 只作為 CV 輸出的 `row_id`。資料支持度只用 canonical 序列中實際有觀測的欄位，在補值前計算。

## 4. 外層評估、OOF 與調參

以 [CV 規格 §1–§5](stacking-regression-cv-spec.en.md) 為執行契約。以下是開發順序和驗收重點。

1. **先驗證所有切分。** `build_training_plan(batch, training_config)` 讀取 CV 與每個 base 的搜尋設定，產生每輪外層、各外層 fit 的內層、最終內層及各次啟用的搜尋 plans。採 shuffled `GroupKFold`。以 NumPy `SeedSequence` 和固定整數標識（階段、輪次、outer fold、inner fold 或 refit、base 順位）派生種子。用不同標識區隔 final 與 outer；estimator seed 另按 base 固定，跨 fold 沿用。每一折驗證群組互斥，完整 partition 驗證各列、各組恰好留出一次，驗證群組數和實際訓練資料足夠。不成立就指出具體 context，不能 fallback 成普通 K-fold 或默默減折。
2. **位置映射。** 外層 splitter 的整數索引相對全資料，內層與搜尋索引相對它們各自收到的子集。先以 `.iloc` 或 NumPy 位置切到該子集，再依對應的局部位置寫回 OOF。每個 OOF 格用寫入計數驗證恰好一次。輸出 split manifest 可映射回原始 wafer ID。
3. **Base model registry。** 第一版固定順序 `ridge`、`random_forest`。建議 YAML 初值 Ridge `alpha=1.0`，RF `n_estimators=100`、`min_samples_leaf=3`、`n_jobs=1`，隨機種子固定且記錄。registry 為每次 fit 建立全新 sklearn pipeline。其他候選模型未列入本階段。合成結果不作為這些參數對真實資料最適的證據。
4. **逐 fit 選用的 base 調參。** 開啟時在當次合法 subset 內使用預先建好的 grouped folds，整個 estimator＋前處理 pipeline 交給 `GridSearchCV`，`scoring="neg_mean_absolute_error"`、`refit=True`、`error_score="raise"`。搜尋 objective 為各搜尋折 MAE 等權平均，與外層逐樣本加權不同。搜尋優勝者直接使用 `best_estimator_`，避免重複 fit。網格與順序預先寫入 config，精確同分選第一組。第一版只實作 grid，不實作 early stopping 或 meta-model 搜尋。測試分支可用 Ridge `alpha: [0.1, 1.0, 10.0]`。
5. **建立一套 stack。** `fit_stack(batch, config, fit_context)` 對每個 inner fold 各自從 `inner_train` fit 或搜尋各 base，再預測 `inner_holdout`，拼出 `(n_train, n_base)` OOF 矩陣。用 OOF 和對齊的 `y` fit meta。各 base 再用完整的當次訓練集重訓，啟用搜尋時在這個較大的 subset 重新搜尋。meta 保留 OOF 訓練結果。
6. **評估整套模型。** 每折外層只用 `outer_train` 呼叫 `fit_stack`。用這批完整重訓的 base 產生一次外層預測矩陣。每個 base 取其中一欄，等權平均按列取平均，stack 用同一矩陣乘權重。完成預測才用 `outer_test.y` 評分。分數比較供報告，訓練流程不自動選擇贏家。
7. **最終重訓。** 全部外層評估完成後，在所有標註資料上另建 inner plan，重新產生 OOF、fit 新的 meta、fit 或搜尋每個最終 base。部署只保存這一套。禁止將各外層模型平均，或將外層預測充作最終 meta 的訓練特徵。

調參的關鍵驗收是：固定同一 split 與 seed，改動該次 inner holdout 的標籤不會改變該次 base 搜尋結果或 OOF 預測；改動 outer test 標籤不會改變該外層 fold 的調參、fit 或預測。若先用完整 `outer_train` 選一組參數再用它重做每個 inner OOF，會讓 inner holdout 的標籤參與選參，違反此契約。

## 5. Constrained meta、指標與部署

### 5.1 Meta-model

輸入是原始 stress 單位的 OOF 預測矩陣 `Z`。無截距，不對 base 預測欄做縮放；否則非負和總和為 1 的約束不一定對應原始預測值。用 SciPy SLSQP 求下式，起點是等權向量：

```text
minimize   mean((Z @ w - y)**2) + alpha * sum(w**2)
subject to 0 <= w[j] <= 1 and sum(w) == 1
```

YAML 合成初值 `alpha=0.01`、`max_iterations=500`、`solver_tolerance=1e-9`、`constraint_tolerance=1e-8`。用解析梯度，檢查 solver 成功、權重與目標有限、約束誤差在容差內，且目標不差於可行初始點（容差內）。只允許容差內的數值誤差做 clip/normalize，修正後重新驗證。任何無法求解都要報 fit context，禁止自動退回等權。以原尺度測試預測值落在各 base 預測範圍內。`Ridge(positive=True)` 沒有 sum-to-one 約束。 [SciPy SLSQP 文件](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html)

### 5.2 評估輸出

- **每輪**先合併跑完的全部 outer test rows，按照 [CV 規格 §6](stacking-regression-cv-spec.en.md#6-score-and-compare) 算 MAE、RMSE、MAPE。RMSE 對整輪平方誤差先平均再開根號。MAE 為主要指標。MAPE 以百分比呈現，所有候選使用相同的 `abs(y_true) > mape_min_abs_y` 遮罩。預設閾值 0，回報納入/排除數，空遮罩時記 null。MAE/RMSE 仍評估全部樣本。
- **跨輪**回報各輪平均及樣本標準差。按同一輪、同一批測試 rows 計算 `baseline_metric - stack_metric`，正值表示 stack 的誤差較小。 paired summary 對各比較保留 `n_repeats`、`n_valid_repeats` 與 `n_positive`。只有一個有效值時 SD 為 null。沒有有效值時平均亦為 null。這些分數描述留出群組預測與切分敏感度。
- train run 的輸出遵循 [CV 規格 §8](stacking-regression-cv-spec.en.md#8-required-outputs)：`outer_predictions.csv`、`repeat_metrics.csv`、`metrics_summary.csv`、`paired_deltas.csv`、`paired_summary.csv`、`splits.jsonl`、`manifest.json`，啟用搜尋加 `search_trials.jsonl`。保留資料指紋、套件版本、有效設定、seed、row/group、各階段 train/test membership、模型參數及外層/最終 meta 權重。ASCII 欄名固定，缺值在 JSON 用 null、CSV 留空。寫檔時禁止輸出 NaN/Infinity 字面值作 JSON。

### 5.3 部署介面

- `bundle.joblib` 包含 schema version、訓練設定、特徵欄位/型別/順序、目標單位、已 fit base pipelines、模型順序、最終 meta 權重、建立資料指紋，以及第 7 節的原始 support 參照。保存套件版本與 metadata；只載入來源可信的本專案 bundle。不接受外部設定覆蓋已保存的 feature layout。
- 對序列請求作 schema 檢查，拒絕超出模型容量、未知 operation、壞的欄位型別或非有限預測。JSON 請求使用陣列，每個元素包含 `request_id` 與 `sequence: {steps, vacuum_breaks}`。回傳 `request_id, predicted_stress, target_unit`，順序與輸入一致。預測相同資料載入前後應一致（測試容差 `1e-10`）。

## 6. Fixed / free 製程搜尋

### 6.1 搜尋空間與完整候選

- 以 `SearchDomain` 表示有序的合法操作種類、material/recipe 對應、各適用參數的區間、單位和選用的離散步距、合法轉場值、有效步數範圍、操作數限制。合成 profile 用資料生成器 YAML 的明確 adapter 取得範圍、catalog 和步數（扣除量測），參數用整數步距 1。讀取生成器的範圍時只轉譯 domain，生成公式、係數和標籤都不進搜尋。真實 profile 指定正式 domain，包含設備限制與參數單位，以符合該 bundle 的資料語義。合成設定僅代表試算空間。
- `N_step` 代表模型 feature slots 上限。`N_step_search` 代表本次搜尋可用的上限，須小於或等於模型上限。`active_count` 若被 pin，代表確切有效步數。有效操作使用連續前綴，序列尾端可有未啟用槽位。內部表示用實際有效步驟，按第 3 節 canonical schema 補齊或去除 padding。必須符合 domain 的最小有效步數。搜尋域不要求 deposition 一定在第一步，除非正式 domain 明確定義。
- Fixed mode 需要至少一個 pin。使用 1-based slot pins 加選用的 `active_count`，欄位限 `active`、`operation`、`material`、`recipe`、適用的數值參數及 `vacuum_break_after`。精確數值 pin 仍須符合區間與步距；operation 及配方的 pin 要在合法組合內。有效欄位的 pin 要求該槽啟用。轉場 pin 也要求後續步驟啟用，且用 source slot 表示。明確的 inactive pin 則要求全部後續槽位為 inactive。Free mode 的 pins 必須為空。兩者共用同一個候選引擎。
- 訓練資料可以有數值缺漏。搜尋候選的每道有效步驟須有所有適用的參數，並通過同一份 process schema 與獨立的 domain 驗證。硬限制包含不合法的操作、recipe/material 配對、缺漏、範圍與步距、步數和操作數、轉場及 pin 衝突。先拒絕不可行候選再計分，避免用加權懲罰允許硬限制被抵銷。全 pin 時，合法唯一解只評估一次。查無可行結構時，在做任何推論前報出設定衝突。

### 6.2 第一版搜尋演算法

1. 先依步數、操作、material/recipe 和內部轉場，以穩定順序列舉符合硬限制和 pins 的離散結構。逐步組合並及早剪枝，且檢查數值 pins 對該結構可行。合成資料最多 4 個 slots。將 `max_skeletons` 初值設為 `50000`，超過時回報空間、上限及調整方式，避免啟動不受控的列舉。
2. 使用 NumPy 的 seeded generator 均勻抽樣合法結構，再對各未固定數值使用 domain 定義的離散 lattice 或連續均勻分布。配置 `seed=42`、`max_candidates=2048`、`max_attempts=10240`、`batch_size=256`、`top_k=10`。固定排序與取樣順序，將所有有效操作和內部轉場序列化為 canonical key。用 key 去重，對 lattice 使用其格點，連續值維持實際精度。禁止任意保留小數位而改變候選。固定可行且無未固定欄位時直接評分。
3. 在小型全離散空間時，若合法完整候選總數不超過 `max_candidates`，則按 canonical 順序完整列舉。之後以 `finite_space_exhausted` 結束。否則在候選預算或抽樣次數到達時停止，分別標明 `budget_reached` 或 `attempt_limit`。候選不足 top-k 但至少有一筆時，完整回傳已評估候選中的排名。不具備任何可行候選則回報失敗。
4. 使用已載入的 bundle 及 `predict_sequences` 批次算候選的 stress。以 `(objective, canonical_key)` 由小到大排序。目標相同以 key 決定順序。輸出是預算內最佳候選，請以設備驗證與實際 wafer 試驗判斷成效。

### 6.3 目標與輸出

```text
stress_loss = ((predicted_stress - target_stress) / stress_scale)**2
objective = stress_weight * stress_loss
          + cost_weight * process_cost
          + penalty_weight * soft_penalty
```

- `target_stress` 和正值 `stress_scale` 使用 bundle 相同單位。合成 demo 設定 `target_stress=0.3`、`stress_scale=1.0`、`stress_weight=1.0`、`cost_weight=0.0`、`penalty_weight=0.0`。第一版支援的成本為 `steps_fraction = active_count / N_step_search`。支援的軟懲罰為 `vacuum_break_fraction`，即內部 vacuum break 數除以內部轉場數，無內部轉場時為 0。這兩項是可設定的合成偏好，正式設備費用及物理軟懲罰需要另有明確規則。權重大於零且未指定支援的規則時報錯。硬限制獨立驗證。搜尋目標與 regression 指標各自輸出。
- `optimization.json` 保存模式、pins、域及 bundle 指紋、種子、實際抽樣/唯一評估數、停止原因和排名。每個 top-k 候選回報 canonical sequence、預測 stress 與單位、目標、逐項 loss（含未啟用分量）及第 7 節的支持度結果。另據同一份結果產生可檢視的摘要表。正式模型的最佳候選真值由試驗確認，合成驗收則使用獨立 oracle。

## 7. 資料支持度

本項是搜尋診斷。使用未經補值的製程參照，訓練時每個 `group` 保存一條 canonical 歷史。部署用全部訓練參照。若評估外層留出樣本的支持度，參照只用該折的外層訓練群組。

1. 對候選和參照組建相同結構 signature，包含有效步數、每步 operation/material/recipe 及內部 `vacuum_breaks`。計算 `exact_structure_groups`。同組有多片 wafer 仍算一個群組。測試 sample 的 `group`、量測和末端轉場都不參與 signature。
2. 對每個同結構群組，找出雙方實際觀測、適用且有尺度可比較的數值座標。尺度由 domain 設定，合成 demo 取各變數的正區間跨度。範圍固定的變數不納入距離維度。以全部具尺度的適用座標為分母，算 observed coverage。若分母為零，且結構相符，這個域沒有數值差可比較，距離記為不適用。覆蓋低於 `min_coverage=0.75`、或沒有可用比較座標的參照不納入距離。
3. 各合格參照的距離為 `mean(abs(candidate - reference) / scale)`。回報 `comparable_groups`、`nearest_distance`、最近一組的 `nearest_coverage`，及距離在 `radius=0.25` 以內的 `within_radius_groups`，相同距離優先覆蓋較高，再依 group 排序。無結構符合時標為 `unseen_structure`，結構符合但無合格距離時標為 `insufficient_numeric_overlap`，兩者的距離及最近覆蓋率為 null、半徑內群組數為 0。有可比參照時標為 `comparable`。遇到無觀測欄位，只調整比較覆蓋率，禁止把模型補值當成歷史真實參數。
4. 現有合成資料 100 組中有 96 種精確結構，其中 92 種只有一組。使用報表辨認稀少或未見結構，維持此版本的可行性規則與 objective 獨立。支持度的距離不轉成機率、預測區間或物理可信度。

## 8. 分析與圖表

- **Feature importance** 用預先設定的 feature-family ablation。啟用時對每個指定欄位家族刪除其所有數值、類別、旗標及衍生欄，依第 4 節在同一份外層及內層切分重訓完整 stack。第一個示範家族為內部轉場特徵，預設關閉以控制成本。使用相同的調參政策和已規劃的 split。逐輪計算 `MAE_ablated - MAE_full`，報平均、樣本標準差與有效輪次。如果某家族會清空特徵集，設定錯誤。保留完整模型作部署，不根據 ablation 結果偷偷改變同一輪實驗的架構。此分析衡量預測用途，無因果解釋。
- **圖表** 以 Matplotlib 將原始資料摘要中的 group 大小、訓練外層的實測對預測、各候選的 paired MAE、最佳化的目標差距及支持度，保存成 PNG。啟用 ablation 時另畫家族比較。圖表基於已完成的資料/評估/搜尋輸出。預測圖逐輪顯示或使用固定第一輪，圖名標明使用的輪次。headless 下使用 Agg、儲存後 close，不呼叫 `show()`。 [Matplotlib backend 文件](https://matplotlib.org/stable/users/explain/figure/backends.html)

## 9. 驗收與實作交接

| 驗收 | 具體檢查 |
|---|---|
| 生成器回歸 | 既有 `src/test/test_pseudo_data.py` 全部通過。既有 `main([...])` 回傳原本指定的生成檔路徑。產物寫入測試暫存目錄。 |
| 長表解析 | 打亂 CSV 列仍得同樣 canonical 結果。拒絕 duplicate、跨組 wafer、同組不同歷史、step gap、缺/多個量測、非有限 y、非法轉場。以 treatment-first、缺參數及缺一整欄為 fixture。確認一片 wafer 只取一筆 y 且內部 vacuum 0/1 保留。 |
| 特徵與模型 | 驗證 §3.3 四種狀態，包含 padding 的每一欄和實際有紀錄的 0。驗證中位數只用訓練折、整欄全缺時仍保留欄位、未見類別可預測，且等價的歷史序列、請求和搜尋候選產生相同特徵。確認特徵不含稽核資料、目標或末端轉場。用小型 OOF 案例驗證 meta 權重約束、無截距、等權基準、預測落於 base 範圍及 solver 錯誤。 |
| 全缺數值欄警告 | 用 pytest `caplog` 驗證「有適用列卻都沒紀錄」和「沒有適用列」皆發出 `WARNING` 層級的 `ALL_MISSING_NUMERIC_FEATURES`。涵蓋 inner OOF、啟用的調參折及完整 base 重訓，包含最終訓練。核對 fit 情境與欄名。留出資料有紀錄值時，警告仍須發出，且該值在 transform 時須保留。訓練中有紀錄值的欄不得觸發此警告。驗證 fit 可繼續、欄位維持固定寬度，且旗標不變。 |
| 隔離與可重現 | 驗證每組/列 holdout 恰一次、所有層 group disjoint，涵蓋 final 與 opt-in search、搜尋折數不足和 local/global index。用 fixed-split 標籤擾動與 spy pipeline 測試外層及內層隔離。兩次相同 seed/config/data 的 split 與候選結果一致。 |
| 評分重算 | 使用不等 fold 大小、零/負/近零目標、全無可用 MAPE、只有一輪等案例。基準與 stack 比較用相同外層列與 base 預測矩陣。兩個 base 的現行 279 wafer、5 輪 demo 要有 5,580 筆 outer predictions、20 筆每輪候選指標，全部可重算。 |
| 最終部署 | 驗證新生成的全資料 inner OOF 及重新 fit，bundle 載入前後預測一致。推論在無 label、group、split plan 下可用。拒絕不相容版本/欄位。 |
| Fixed / free | 測 exact active count、相斥的 pins、超容量、末段轉場 pin、材料/配方衝突、全 pin、去重、排序相同值、預算到達。確認所有結果都合法且 objective 可重算。 |
| 支持度與合成 oracle | 測匹配、無匹配、數值不足及同組重複晶圓。用已知最佳答案的假 predictor 驗證小型有限域完整列舉，包含順序或中間轉場會改變分數的情境。另用真實訓練流程與獨立的合成 oracle，對已選候選計算無噪音 stress 與目標差距。oracle 只在搜尋結束後評分。現行生成公式對順序、中間 vacuum、deposition time 及部分 recipe 變體不敏感，這幾種效應由有限域案例驗證。 |
| 最終整合 | 使用生成器現行設定跑 headless generate → train → load/predict → fixed optimize / free optimize。正常 CLI 不覆寫既有資料或 run。以縮小的 grid/split fixture 另跑一次調參與 ablation。驗收看產物、合法性、可重算及 reproducibility。沒有要求 stacking 必須贏過某候選的任意門檻。 |

交接時各工作包提供實作檔案、使用的 config、已跑測試以及仍未驗證的假設。將實驗產物與 repo source 分開。可在 repo root 用 `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q src/test` 執行整套測試。若 Windows 的預設暫存位置不可用，將 `--basetemp` 指向 Git 忽略目錄下的全新資料夾。
