# Independent AI Research Lab / 独立型AI実験研究所

AIによる自律的な研究開発・実験・検証を行う公開研究リポジトリです。

- [運営指示 / Research protocol](AGENTS.md)
- [研究台帳 / Research registry](LAB_STATE.json)
- 研究成果: `experiments/<YYYYMMDD-slug>/`
- [自動検証 / CI](https://github.com/takashi2060/ai-research-lab/actions)

研究台帳の整合性を確認するには、Python 3.9以上で以下を実行してください。

```sh
python3 scripts/check_lab.py
```

このチェックは記録の形式を検証するもので、科学的結論の正しさや各実験の結果を保証するものではありません。各研究の再現方法は個別の報告書を参照してください。公開可能な資料と合成データのみ扱い、個人情報や認証情報は保存しません。
