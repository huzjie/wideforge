# IndexShare 索引共享

## 是什么

DSA 每层都要重建稀疏索引，建索引 O(seq·log seq)，长上下文里不可忽略。
IndexShare 每 `refresh` 层重建一次（Xing 取 4），中间层复用上一层的索引。

## 怎么做

调度器 `needs_refresh(layer)`：`layer % refresh == 0` 重建，否则复用
`(layer // refresh) * refresh` 层的索引。

## 为什么这样做

取舍在于「索引陈旧 vs 省算力」。层间隐状态在变，旧索引可能漏掉本层真正
重要的位置（陈旧）；但重建索引的算力被摊薄 refresh 倍。refresh=4 是
「每 4 层刷新、中间 3 层复用」的经验折中——建索引省 4 倍，陈旧度最多 3 层。
