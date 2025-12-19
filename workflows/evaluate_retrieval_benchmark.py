import json
import matplotlib.pyplot as plt

if __name__ == "__main__":
    tests_with_different_retrieval_settings = [
        "retrieval_results/all_retrieval_results_BM25.json",
        "retrieval_results/all_retrieval_results_rerank.json",
        "retrieval_results/all_retrieval_results.json",
    ]
    with open("src/ms5_ragss/benchmark_questions.json", "r", encoding="utf-8") as f:
        benchmark_questions = json.load(f)
    results_summary = []
    fig2, ax2 = plt.subplots(1, 4, figsize=(10, 5))
    for label_test, test_file in zip(["Option C", "Option B", "Option A"], tests_with_different_retrieval_settings):
        print(f"Evaluating retrieval benchmark results from: {test_file}")
        # Load benchmark results from JSON file
        with open(test_file, "r", encoding="utf-8") as f:
            benchmark_results = json.load(f)
        # Plot retrieval settings vs hybrid score
        fig, ax = plt.subplots(1, len(benchmark_results), figsize=(15, 5))
        for results in benchmark_results:
            test_cases = results["test_cases"]

            for tc in test_cases:
                if tc['alpha'] == 0.7:
                    scores = [q["hybrid_score"] for q in tc["results"]]
                    ax2[benchmark_results.index(results)].plot(
                        range(1, len(scores) + 1),
                        scores,
                        marker="o",
                        label=f"{test_file.replace('retrieval_results/all_retrieval_results_', '').replace('.json', '')}",
                    )

                    ax2[benchmark_results.index(results)].grid(True)
                    ax2[benchmark_results.index(results)].set_xlabel("Retrieved chunks")
                    ax2[benchmark_results.index(results)].set_ylabel("Hybrid Score")
                    ax2[benchmark_results.index(results)].legend()
                    # log scale for y axis
                    ax2[benchmark_results.index(results)].set_yscale("log")
                label = f"alpha={tc['alpha']:.2f}, beta={tc['beta']:.2f}"
                scores = [q["hybrid_score"] for q in tc["results"]]
                ax[benchmark_results.index(results)].plot(
                    range(1, len(scores) + 1), scores, marker="o", label=label
                )
                ax[benchmark_results.index(results)].grid(True)
            ax[benchmark_results.index(results)].set_title(
                f"Benchmark: {results['question_id'] }"
            )
            # axis limits 0 to 1 for y axis
            ax[benchmark_results.index(results)].set_ylim(0, 1)
            ax[benchmark_results.index(results)].set_xlabel("Retrieved chunks")
            ax[benchmark_results.index(results)].set_ylabel("Hybrid Score")
        ax[3].legend()
        plt.tight_layout()
        output_image = test_file.replace(".json", ".png")
        plt.savefig(output_image)
        # test retrieval accuracy per benchmark question in terms of the retrieved pdfs
        for counter, results in enumerate(benchmark_results):
            test_cases = results["test_cases"]
            bechmark_target = benchmark_questions[counter]["file_name"].replace(".pdf", "")
            for tc in test_cases:
               pdf_chucks = set([q['doc_chunck'].replace("Doc:", "") for q in tc["results"]])
            pdf_in_target = any(bechmark_target in pdf for pdf in pdf_chucks)
            # in which position is the target pdf found
            target_positions = [i+1 for i, q in enumerate(tc["results"]) if bechmark_target in q['doc_chunck']]
            print(f"Benchmark Question: {results['question_id']}, Target Found: {pdf_in_target}, Chunck found at positions: {target_positions}")
            results_summary.append({
                "test_file": test_file,
                "target_positions": target_positions
            })
    ax2[0].set_title("Benchmark 1")
    ax2[1].set_title("Benchmark 2")
    ax2[2].set_title("Benchmark 3")
    ax2[3].set_title("Benchmark 4")
    ax2[0].set_ylabel("Hybrid Score")
    ax2[2].set_xlabel("Retrieved chunks")
    plt.tight_layout()
    plt.savefig("retrieval_results/comparison_retrieval_settings.png")
