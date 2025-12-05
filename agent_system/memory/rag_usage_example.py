"""
RAG Memory 使用示例

演示如何使用带有BAAI FlagEmbedding的RAG增强记忆管理器
"""

from agent_system.memory import RAGMemory

# ============================================================================
# 示例 1: 使用简单文本相似度（不需要额外依赖）
# ============================================================================
print("示例 1: 简单文本相似度模式")
print("=" * 60)

# 初始化RAG记忆（使用简单相似度）
simple_rag_memory = RAGMemory(
    max_recent_length=5,          # 保留最近5条记忆
    use_simple_similarity=True    # 使用简单文本相似度
)

# 重置记忆（假设有2个并行环境）
batch_size = 2
simple_rag_memory.reset(batch_size)

# 存储一些记忆
records = [
    {
        "text_obs": ["你好，今天天气很好", "早上好，阳光明媚"],
        "action": ["回复：是的，天气不错", "回复：确实是好天气"]
    },
    {
        "text_obs": ["请问现在几点了", "你知道时间吗"],
        "action": ["回复：现在是10点", "回复：大约10点左右"]
    },
    {
        "text_obs": ["天气怎么样", "今天气温多少"],
        "action": ["回复：天气晴朗", "回复：大约25度"]
    }
]

for record in records:
    simple_rag_memory.store(record)

# 获取记忆（不启用检索）
print("\n不启用检索，只获取最近记忆：")
contexts, lengths = simple_rag_memory.fetch(history_length=2)
for i, context in enumerate(contexts):
    print(f"\n环境 {i}:")
    print(context)

# 获取记忆（启用RAG检索）
print("\n\n启用RAG检索，查询关于天气的记忆：")
query_texts = ["天气如何", "气温情况"]
contexts, lengths = simple_rag_memory.fetch(
    history_length=2,
    enable_retrieval=True,
    query_texts=query_texts,
    retrieval_top_k=2
)
for i, context in enumerate(contexts):
    print(f"\n环境 {i}:")
    print(context)


# ============================================================================
# 示例 2: 使用BAAI FlagEmbedding（需要安装FlagEmbedding）
# ============================================================================
print("\n\n" + "=" * 60)
print("示例 2: FlagEmbedding模式（需要安装 FlagEmbedding）")
print("=" * 60)

try:
    # 初始化RAG记忆（使用FlagEmbedding）
    embedding_rag_memory = RAGMemory(
        max_recent_length=5,
        use_simple_similarity=False,                    # 使用embedding检索
        embedding_model_name='BAAI/bge-large-zh-v1.5', # 使用中文模型
        query_instruction="为这个句子生成表示以用于检索相关文章：",
        use_fp16=True,                                  # 使用FP16加速
        device=None                                     # 自动选择设备
    )
    
    # 重置记忆
    embedding_rag_memory.reset(batch_size)
    
    # 存储记忆（会自动计算embeddings）
    for record in records:
        embedding_rag_memory.store(record)
    
    # 获取记忆（启用embedding-based RAG检索）
    print("\n启用Embedding RAG检索，查询关于天气的记忆：")
    contexts, lengths = embedding_rag_memory.fetch(
        history_length=2,
        enable_retrieval=True,
        query_texts=query_texts,
        retrieval_top_k=2
    )
    for i, context in enumerate(contexts):
        print(f"\n环境 {i}:")
        print(context)
    
    print("\n✓ FlagEmbedding模式运行成功！")

except ImportError as e:
    print(f"\n✗ FlagEmbedding未安装: {e}")
    print("请运行: pip install FlagEmbedding")


# ============================================================================
# 示例 3: 在多轮交互中使用RAG记忆
# ============================================================================
print("\n\n" + "=" * 60)
print("示例 3: 多轮交互场景")
print("=" * 60)

# 模拟长对话
rag_memory = RAGMemory(max_recent_length=3, use_simple_similarity=True)
rag_memory.reset(1)  # 单个环境

# 模拟10轮对话
conversation_turns = [
    ("你好，我想了解Python", "Python是一种编程语言"),
    ("Python有什么特点", "Python语法简洁，易于学习"),
    ("我想学习机器学习", "机器学习是AI的重要分支"),
    ("Python适合机器学习吗", "是的，Python有很多ML库"),
    ("比如有哪些库", "比如scikit-learn、PyTorch等"),
    ("PyTorch是什么", "PyTorch是深度学习框架"),
    ("它和TensorFlow的区别", "PyTorch更灵活，TensorFlow更成熟"),
    ("我该学哪个", "建议从PyTorch开始"),
    ("Python还能做什么", "还可以做Web开发、数据分析等"),
    ("那我应该从哪里开始", "建议先学Python基础语法"),
]

for obs, action in conversation_turns:
    rag_memory.store({
        "text_obs": [obs],
        "action": [action]
    })

# 查询之前关于Python特点的讨论
print("\n用户当前问题：'告诉我更多关于Python的信息'")
print("\n检索到的相关历史记忆：")
contexts, _ = rag_memory.fetch(
    history_length=2,           # 只显示最近2条
    enable_retrieval=True,
    query_texts=["Python的特点和用途"],
    retrieval_top_k=3           # 检索3条最相关的历史
)
print(contexts[0])

print("\n" + "=" * 60)
print("示例完成！")

