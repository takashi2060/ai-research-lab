# 事前計画：安全に「計算しない」符号探索 / 2027-01-02 JST
ID 20270102-certified-hybrid-search。前研究20270102-depth-budgeted-code-searchの指示された続編。AGENTS、台帳、前報告、旧R001〜R014の記録目録と関連R002/003/013/F04冒頭を確認。配置・位相・ノイズ推定でなく評価予算と厳密枝刈り。異分野新規採択ではないので再採点しない。前系列の採択94点。

## 1 モデルと目的
n48/96/192、情報k=n/2を偶数に置いた環、r8、各有向隣接XORを8回、E,O,E,Oの単位層、各辺2方向を反対順に、L32・2nrゲート固定。状態は8個のnbit方向パターン。1辺の1ラウンドまたは全ラウンド方向交換（半々）、方式間共通提案。訓練m=3n/8、一様12、単一burst12、全24異なるmask。残存出力集合Mで入力列c_iの観測署名s_i=c_i∧M、D=k−rank(s_i)、Q=k−非零の異なるs_iの個数。Qは単列/ペア関係が生成するkernel次元で0≤Q≤D。全訓練maskの真目的 J=(-ΣD, #D=0, Σ列重み) の厳密辞書式最大化。short目的 (-ΣQ,#Q=0,Σ列重み)。QはDの下界でありDの推定値ではない。

## 2 比較
同一初期符号・共通提案で6手法。
- rank: 全24mask真rankを計算するgreedy。
- early: 部分rankによる安全棄却。未評価maskのD下界0、完全復元上界1。評価順は incumbent のD降順（同点mask index昇順）。楽観keyが incumbent J以下ならその候補は棄却。未評価を0と仮定した実際の採用は禁止。初期と採用candidate全mask計算。
- cert: 同じearlyにQによる個別下界を加える。全24maskのQを先に算出し、Jの楽観上界(-ΣQ,#Q=0,weight)がincumbent以下ならrankを呼ばない。以後rankで逐次下界を更新、成功数上界も更新。順序はearlyと同じ。両者は等候補・同じ初期状態なら厳密rankと全採否・最終符号が同じという定理（真Jが楽観key以下なので棄却された候補は改善不可能、非棄却は真J計算、帰納法）。
- short: Qのみでgreedy。真rankは学習時に計算しない。
- switch: shortから開始。初期、16候補毎、直近12候補採用なしの最初の該当時、または64候補完了時に現incumbentの真rank全24を診断（同一候補時点の重複は1回）。診断で平均(D−Q)≥0.5bit、12連続不採用、または64完了で永久にcertへ切替。切替後は厳密棄却。診断費用も計上。真rankを使った短い段階の候補選択はしない。
- random-best: 毎候補をランダムウォークとして採用、全24真rankで最良訪問候補（初期含む）を選択。
各方式は実際に必要なQ/rankのみ計算する。rank評価1回は1maskのGF2 rank呼出し、Q評価も1mask。エンコード回数、採用、枝刈り数、候補途中打切り、CPU時間を記録。マスク生成、保留検査は検索時間外。探索時間は単一プロセス process_time_ns の差、実機ゲート遅延ではない。初期評価・診断は検索予算内。

## 3 予算3条件
seed 500..511、初期periodic/fresh（初回方向共有）、各n、6手法。各条件同一seedと提案で対応。評価順序をseedでシャッフル。3条件は別々に初期化。
- count: 128候補処理（全手法、初期別）。
- rankcap: 真rank呼出し1536回以内の上限＋最大512候補。rank上限に達したら必要なrankを呼ぶ直前で止め、未判定候補は採用しない。Qのみ手法はrank支出0で候補上限まで、等rank消費ではなく上限比較。初期は各方式の必要な評価を計上。
- cpu: CPU時間.12秒を各探索に与え最大1024候補、次候補前に時間を確認。始めた候補は完了を許し（診断含む）、超過の量を記録。CPU時刻で異なる候補になることからこの条件のbit一致は要求しない。候補数の差は改善の原因候補。処理順をシードでランダム化し同じn/seed/起点の全方式を同じプロセスで連続測定。時間制約は機材固有。
主指標: 率m=3n/8の保留4形状平均D（各形状を等重み）。一様48、学習maskを除く全単一burst、二分割burst48、三分割burst48。分割はほぼ等長の環上区間、互いに非接触。m=n/4,7n/16の未知率も各形状、各mask集合内一意、訓練と重ならない。真rankとQを学習後のみ独立評価し、訓練D/Q、完全復元率、平均D−Q、最悪欠損、候補数、CPU時間を保存。全burstも訓練含む参考で別計算。n192,m72,連続burstはL32光円錐により全開始点復元不能、確認する（前研究理論）。
H1: count全72対応でrank/early/certの採否列・最終状態が厳密一致し、n96周期起点でcertのrank呼出しをrank比25%以上削減（seed平均比）。
H2: CPU条件n96周期起点でrank−certの保留平均D≥0.3bitかつseedペア95%bootstrap下端>0。
H3: rankcap条件n96周期でearly−certの保留平均D≥0.3bitかつ区間下端>0。
H4: count n48 freshでshort−switchの保留平均D≥0.15bitかつ区間下端>0。成功/失敗とも記録する。
その他は記述。bootstrap2000 seed対再標本化、有限標本記述で多重比較補正なし。

## 4 計算単価と小型検証
上記とは独立 seed600..607、n48/96/192・periodic/freshの固定cols×train24 masksを先に生成し、Q計算のみ、rank計算のみ、エンコード+列変換のみを同一データに対し順序交互で5反復測時（CPU ns、中央値、反復繰返しによる非独立性明記）。H5: n96のQ単価がrankの1/3以下。全体時間は変換・境界計算 overhead を含む別結果。
n12/16、r4（L16）、独立seed700..715、周期/fresh、count128と同一探索（短い手法も比較、主手法rank/early/cert/switch/short/random-best）。全2^k−1非零入力の真d、d2とQ=0の誤保証反例を検査。m=floor(3n/8)の全消失集合で真d以下の証明（最小重み列挙・その支持を消すとrank欠損）。小サイズでは訓練一様12+burst12を確保できない場合、burstはn開始点の半分（n12=6,n16=8）としてmask数を縮小、保留全固定サイズmask（訓練は除く）。n12/16は探索予算の普遍性検査でなく証明と安全枝刈りの再検証。全条件で同一ゲート多重集合、L、逆順、rank列行一致、Q生成kernel、保留分離をテスト。
終了: 規定全条件・仮説判定、時間条件の不確実性、失敗・次工程を記録。安全棄却の同値性は全結果で確認、仮説不支持でも完了。依存Python標準ライブラリ。再現は非時間条件でバイト照合（時間列除く）、時間条件は再測定変動可。

## 5 参考（一次資料・作品）
- Kutin et al., Computation at a distance, https://arxiv.org/abs/quant-ph/0701194 ; Gullans et al., https://doi.org/10.1103/PhysRevX.11.031066 （線形局所回路/量子低depth符号、ここは古典環）。
- Li et al., Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization, https://jmlr.org/papers/v18/16-558.html （多忠実度/資源配分。こちらは確率的近似淘汰でなく数学的に安全な下界と代理切替）。
- Minouxのlazy greedyに関する実装 https://github.com/decile-team/submodlib/blob/master/docs/source/optimizers/lazyGreedy.rst （上界で厳密評価を省く発想。本目的の劣モジュラ性は仮定しない）。
- 開発者コミュニティ https://github.com/optuna/optuna/discussions/6525 、Ribeiroの教育作品 https://homes.cs.washington.edu/~marcotcr/blog/greedy-submodular/ 。前研究のHF索引・Quirk作品を参照。コード/データは外部から取得・実行・転載なし。
