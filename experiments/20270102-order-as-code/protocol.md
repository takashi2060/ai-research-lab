# 事前計画: 順序が符号になるか / 2027-01-02 JST
実験ID 20270102-order-as-code。結果を計算する前に固定。

## 選定（主観の100点評価）
|候補|意外性30|好奇心25|独創性20|発展15|実現10|合計|
|---|---:|---:|---:|---:|---:|---:|
|同じ局所可逆XORゲートの順序だけで消失通信の性能が変わる|28|24|18|14|10|94|
|グラフ欠損センサと力学状態の識別（観測可能性）|25|23|16|14|9|87|
|タイル自己組立の順序と局所誤り訂正（成長・物理）|28|23|16|13|7|87|

旧R001〜R014の主記録冒頭および続編の目録、GitHubの8件の完了台帳と直近報告を確認。R002/003は静的なパリティ配置、R013は位相境界と消失下の大域記憶、R009は砂山の履歴推定、R012は季節作用順序。本研究は同一物理配線・同一ゲート多重集合で時間順序のみを変える古典可逆符号化。隣接領域はあるが同じ問いの記録は確認していない。候補2は過去の観測系列、候補3は物理的成長模型の不足を考慮。科学的新規性は未確認。

## モデル
n=24,48,96、k=n/2。環状のnビット。初期k情報ビットは偶数位置(interleaved)または0..k-1(block)、他は既知ゼロ。ゲート (i,j) は j ← j XOR i。各有向隣接辺を1ラウンドに1回ずつ、r=2,4,8,16ラウンド分の全2nrゲートを使う。4条件はゲートの多重集合が完全に同じ:
- periodic: 初回の一様シャッフルを全r回反復。
- fresh: 初回はperiodicと同一、後の各ラウンドは独立シャッフル。
- shuffled: 全2nrゲートを一括シャッフル（1ラウンド毎の均等を課さない）。
- brick: 偶数辺の片方向層・逆方向層と奇数辺のそれら、計4互いに素な層を固定順で反復（この層順は1種類のみ）。
非同予算参考: identity（無ゲート）、dense（iid二値n×kをfull rankまで再生成、局所性なし）。全方式で入力情報量と出力数は同じ。密符号は局所ゲート予算の比較ではない。時間はゲート数同一だが並列depthは同一でない。研究対象は古典ビット、量子実装ではない。

## 測定・事前仮説
符号化行列Gの行はkビットの整数。全列rank=k。消失位置既知、未消失行のGF(2) rank=ρ。完全復元はρ=k、剩余曖昧性k-ρビット。情報ビット一つの反転による出力反転数（列重み）を平均・最小測定。行重複・ゼロ行も測る。消失数m=n/4,3n/8,n/2（固定数、独立ベルヌーイではない）。各条件で一様32個のマスク（復元抽出）と環上の全n連続区間。seed=0..23、方式と配置間で同一乱数マスクを共有。burst全位置平均は各符号について厳密。乱数回路seedが独立単位（マスク数を独立研究数としない）。seedペア差に2000回percentile bootstrap 95%区間、brick/identityは固定回路なのでseed由来の区間はランダムマスクに限る。Python stdlibのみ（乱数 random.Random、整数GF2）。

- H1（主要）n=48,r=8,interleaved,m=18,一様消失: fresh−periodicの完全復元率差が+0.10以上、かつseedペア区間下端>0。
- H2 n=48,r=4,m=12,fresh,burst: interleaved−blockの完全復元率差が+0.20以上、かつseedペア区間下端>0。
- H3「拡散度だけでは性能を決められない」構成的な反例: n=8,k=4,interleaved、各有向辺1回（16ゲート）を2000乱数順序。全C(8,3)=56一様消失、全8 burstを厳密計算。同じ**順序付き4個の列重み**の2回路で一様完全復元率差>=0.20となるペアが存在するか。全ペア探索の選択結果で頻度の母集団推定ではない。詳細ゲート順序・G・完全復元率を保存。n=48,r=8の相関も探索的記述。
- 補助: 回路ごとの最悪burst欠損、平均欠損、予算別曲線、denseのfull-rank理論値（未条件化iidと条件化した分母の比）。完全消失・無消失・rankの既知例、逆順で全ビット復元、ゲート多重集合、全小型入力の列重み/総当たり復号一致を検査。
終了基準: 全予定seed・条件・小型2000試行完了、主仮説判定、全テストPASS、再現ログ・CSV・失敗/限界を保存。閾値未達でも研究は完了とする。バグ修正時は記録し結果再計算。実物・大規模漸近・未知消失位置、ビット反転は対象外。予算は無料ローカルCPUのみ。

## 参考探索（文献・実装・作品の着想のみ）
- Patel, Markov, Hayes, Optimal synthesis of linear reversible circuits, QIC 8 (2008), https://arxiv.org/abs/quant-ph/0302002 / https://doi.org/10.26421/QIC8.3-4-4 。CNOT行基本変形。各符号の最少合成ではなく固定多重集合の順序効果を比較する。
- Gullans et al., Quantum Coding with Low-Depth Random Circuits, PRX 11 (2021), https://doi.org/10.1103/PhysRevX.11.031066 。量子符号の局所回路の研究、本実験の古典ランク模型とは別。
- Probability of complete decoding of random codes for short messages, https://doi.org/10.1049/el.2014.3977 。二値ランダム行列の完全復号の有限長評価。
- GitHub Qiskit LinearFunction https://github.com/Qiskit/qiskit/blob/main/qiskit/circuit/library/generalized_gates/linear_function.py （公開実装の存在確認、転用なし）、Craig Gidneyの実験作品 Quirk https://algassert.com/2016/05/22/quirk.html （量子回路の対話可視化）、開発者議論 https://news.ycombinator.com/item?id=39836797 （消失符号の費用、非一次科学根拠）。
- Hugging Face Papers https://huggingface.co/papers/2406.14527 （qLDPCの復号研究の索引、古典模型には転用なし）。
- 候補2: https://arxiv.org/abs/2201.07256 機能的観測可能性。候補3: https://users.cs.duke.edu/~reif/courses/molcomplectures/TilingAssembly/AssemblyErrorCorrection/ProofreadingTileSetsWinfree.pdf Winfree/Bekbolatov、https://github.com/IJDykeman/wangTiles 個人制作。引用は書誌・要約のみ、外部コードやデータは取得・実行・転載しない。
