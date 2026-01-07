# test_components.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from vector_store import MedicalVectorStore
from generator import MedicalRAGGenerator

# 测试向量存储
print("测试向量存储...")
vector_store = MedicalVectorStore()
if hasattr(vector_store, 'embedding_model'):
    print("✅ vector_store 有 embedding_model 属性")
else:
    print("❌ vector_store 没有 embedding_model 属性")

# 测试生成器
print("\n测试生成器...")
generator = MedicalRAGGenerator(retriever=None)
if hasattr(generator, 'embedding_model'):
    print("✅ generator 有 embedding_model 属性")
else:
    print("❌ generator 没有 embedding_model 属性（这是正常的）")

print("\n测试完成！")