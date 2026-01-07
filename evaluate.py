
# evaluate.py (修正版核心片段)
import sys
import os
import json
import time
import pandas as pd
from typing import List, Dict, Any, Tuple
import numpy as np
from rouge_score import rouge_scorer
import matplotlib.pyplot as plt

# 将项目路径加入系统路径，确保能导入你的模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

def run_evaluation():
    """
    主评测函数：执行检索质量、生成质量和系统性能三方面评测。
    """
    print("=" * 80)
    print("医疗RAG系统 - 综合性能评测")
    print("=" * 80)
    
    # 1. 加载你的系统组件
    print("\n[1/4] 加载系统组件...")
    from vector_store import MedicalVectorStore
    from generator import MedicalRAGGenerator
    from pymilvus import Collection, utility
    
    # 初始化向量存储
    vector_store = MedicalVectorStore(collection_name="medical_knowledge_v1")
    if not vector_store.connect_to_milvus():
        print("❌ 连接Milvus失败，请确保服务已启动。")
        return
    vector_store.collection = Collection("medical_knowledge_v1")
    vector_store.collection.load()
    
    # 初始化生成器（如已加载会很快）
    generator = MedicalRAGGenerator(retriever=vector_store)
    print("✅ 系统组件加载完毕。")
    
    # 2. 加载测试问题集（这里从你的问题文件中抽样）
    print("\n[2/4] 加载测试问题集...")
    questions_path = "Data/Questions/medical_questions.json"
    with open(questions_path, 'r', encoding='utf-8') as f:
        all_questions = json.load(f)
    
    # 随机抽取N个问题作为测试集（确保可重复性）
    np.random.seed(42)  # 固定随机种子，使每次结果一致
    sample_size = min(50, len(all_questions))  # 测试50个问题
    test_questions = np.random.choice(all_questions, sample_size, replace=False).tolist()
    
    print(f"   从 {len(all_questions)} 个问题中随机抽取 {len(test_questions)} 个作为测试集。")
    
    # 3. 执行自动评测
    print("\n[3/4] 开始自动评测（这需要一些时间）...")
    
    results = []
    performance_stats = {
        'total_queries': 0,
        'total_time': 0.0,
        'encoding_times': [],
        'retrieval_times': [],
        'generation_times': []
    }
    
    rouge_evaluator = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)  # 用于评估生成文本相似度
    
    for i, qa in enumerate(test_questions):
        question = qa.get('question', '')
        ground_truth = qa.get('answer', '')  # 标准答案，用于计算ROUGE分数
        
        if not question:
            continue
            
        print(f"  处理进度: {i+1}/{len(test_questions)} - {question[:60]}...")
        
        # 记录开始时间
        query_start = time.time()
        
        try:
            # === 步骤A：检索环节 (记录耗时) ===
            encode_start = time.time()
            # 【核心修正】从vector_store获取embedding_model，而非generator
            query_embedding = vector_store.embedding_model.encode([question])
            encode_time = time.time() - encode_start
            performance_stats['encoding_times'].append(encode_time)
            
            retrieval_start = time.time()
            retrieved_chunks = vector_store.search_similar_chunks(question, top_k=3)
            retrieval_time = time.time() - retrieval_start
            performance_stats['retrieval_times'].append(retrieval_time)
            
            # === 步骤B：生成环节 (记录耗时) ===
            context_texts = [chunk['text'] for chunk in retrieved_chunks]
            generation_start = time.time()
            
            # 使用生成器生成答案
            generated_answer = generator.generate_from_context(question, context_texts)
            
            generation_time = time.time() - generation_start
            performance_stats['generation_times'].append(generation_time)
            
            total_time = time.time() - query_start
            performance_stats['total_time'] += total_time
            performance_stats['total_queries'] += 1
            
            # === 步骤C：计算检索相关性分数 (自动版) ===
            # 方法：使用生成的答案与检索到的文本计算ROUGE-L，作为相关性的代理指标
            retrieval_scores = []
            for chunk in retrieved_chunks:
                # 计算每个检索块与标准答案的相似度
                if ground_truth and chunk['text']:
                    try:
                        # 修正：RougeScorer使用的是score()方法，不是get_scores()
                        score = rouge_evaluator.score(ground_truth[:500], chunk['text'][:500])
                        retrieval_scores.append(score['rougeL'].fmeasure)
                    except:
                        retrieval_scores.append(0.0)
                else:
                    retrieval_scores.append(chunk['similarity_score'] / 20.0)  # 归一化近似
            
            avg_retrieval_score = np.mean(retrieval_scores) if retrieval_scores else 0.0
            
            # === 步骤D：计算生成质量分数 ===
            if ground_truth and generated_answer:
                try:
                    # 修正：RougeScorer使用的是score()方法，不是get_scores()
                    score = rouge_evaluator.score(ground_truth, generated_answer)
                    rouge_l_score = score['rougeL'].fmeasure
                except:
                    rouge_l_score = 0.0
            else:
                rouge_l_score = 0.0
            
            # 存储本次评测结果
            results.append({
                'question_id': i+1,
                'question': question[:100],
                'retrieval_score': round(avg_retrieval_score, 4),
                'generation_score': round(rouge_l_score, 4),
                'encode_time_ms': round(encode_time * 1000, 2),
                'retrieval_time_ms': round(retrieval_time * 1000, 2),
                'generation_time_ms': round(generation_time * 1000, 2),
                'total_time_ms': round(total_time * 1000, 2),
                'retrieved_chunks': len(retrieved_chunks)
            })
            
        except Exception as e:
            print(f"     处理问题失败: {e}")
            continue
    
    # 4. 生成评测报告
    print("\n[4/4] 生成评测报告...")
    
    if not results:
        print("❌ 没有有效的评测结果。")
        return
    
    # 转换为DataFrame便于分析
    df = pd.DataFrame(results)
    
    # 计算汇总统计
    avg_retrieval = df['retrieval_score'].mean() * 100  # 转换为百分比
    avg_generation = df['generation_score'].mean() * 100
    avg_total_time = df['total_time_ms'].mean() / 1000.0
    
    # 耗时分布统计
    avg_encode = np.mean(performance_stats['encoding_times']) if performance_stats['encoding_times'] else 0
    avg_retrieval_time = np.mean(performance_stats['retrieval_times']) if performance_stats['retrieval_times'] else 0
    avg_generation_time = np.mean(performance_stats['generation_times']) if performance_stats['generation_times'] else 0
    
    # 5. 输出评测报告
    print("\n" + "=" * 80)
    print("评测报告摘要")
    print("=" * 80)
    print(f"测试问题数量: {len(df)}")
    print(f"评测时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    print("1. 检索效果")
    print("-" * 40)
    print(f"   检索相关性平均得分: {avg_retrieval:.2f}%")
    print(f"   最高得分: {df['retrieval_score'].max()*100:.2f}%")
    print(f"   最低得分: {df['retrieval_score'].min()*100:.2f}%")
    print(f"   标准差: {df['retrieval_score'].std()*100:.2f}%")
    print()
    
    print("2. 生成效果")
    print("-" * 40)
    print(f"   生成质量平均得分 (ROUGE-L): {avg_generation:.2f}%")
    print(f"   最高得分: {df['generation_score'].max()*100:.2f}%")
    print(f"   最低得分: {df['generation_score'].min()*100:.2f}%")
    print()
    
    print("3. 系统性能")
    print("-" * 40)
    print(f"   端到端平均响应时间: {avg_total_time:.2f}秒")
    print(f"   各环节耗时占比:")
    print(f"     - 查询编码: {avg_encode:.3f}秒 ({avg_encode/avg_total_time*100:.1f}%)")
    print(f"     - 向量检索: {avg_retrieval_time:.3f}秒 ({avg_retrieval_time/avg_total_time*100:.1f}%)")
    print(f"     - 答案生成: {avg_generation_time:.3f}秒 ({avg_generation_time/avg_total_time*100:.1f}%)")
    print()
    
    print("4. 详细数据")
    print("-" * 40)
    print("   前10个问题的评测结果:")
    print(df.head(10).to_string(index=False))
    
    # 6. 保存详细结果到文件
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_file = f"evaluation_results_{timestamp}.csv"
    report_file = f"evaluation_report_{timestamp}.txt"
    
    df.to_csv(results_file, index=False, encoding='utf-8-sig')
    
    # 保存完整报告到文本文件
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("医疗RAG系统评测报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"测试问题数量: {len(df)}\n\n")
        
        f.write("1. 检索效果\n")
        f.write(f"   平均相关性得分: {avg_retrieval:.2f}%\n\n")
        
        f.write("2. 生成效果\n")
        f.write(f"   平均ROUGE-L得分: {avg_generation:.2f}%\n\n")
        
        f.write("3. 系统性能\n")
        f.write(f"   平均响应时间: {avg_total_time:.2f}秒\n")
        f.write(f"   编码耗时: {avg_encode:.3f}秒 ({avg_encode/avg_total_time*100:.1f}%)\n")
        f.write(f"   检索耗时: {avg_retrieval_time:.3f}秒 ({avg_retrieval_time/avg_total_time*100:.1f}%)\n")
        f.write(f"   生成耗时: {avg_generation_time:.3f}秒 ({avg_generation_time/avg_total_time*100:.1f}%)\n\n")
        
        f.write("4. 详细结果\n")
        f.write(df.to_string(index=False))

if __name__ == "__main__":
    run_evaluation()