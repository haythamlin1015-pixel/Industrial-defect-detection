"""Compare five digital brightness levels with a fixed model and threshold."""
from common import load_model, metrics, open_rgb, original_threshold, output_dir, predict, read_csv, save_json, write_csv
from data_inputs import DATA, ROOT, load_public_split
from PIL import ImageEnhance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    model, _ = load_model()
    threshold = original_threshold()
    out = output_dir("lesson15")
    tests = [r for r in load_public_split() if r["split"] == "test"]
    factors = [0.70, 0.85, 1.0, 1.15, 1.30]
    all_rows, summaries = [], []
    for factor in factors:
        condition = []
        for r in tests:
            image = ImageEnhance.Brightness(open_rgb(DATA / r["path"])).enhance(factor)
            score, _ = predict(model, image)
            condition.append(dict(path=r["path"], factor=factor, label=int(r["path"].split("/")[1] != "good"),
                                  score=score, predicted_anomaly=int(score > threshold)))
        all_rows.extend(condition)
        summary = dict(factor=factor, **metrics(condition, threshold))
        summaries.append(summary)
        print(summary, flush=True)
    baseline = {r["path"]: r["score"] for r in all_rows if r["factor"] == 1.0}
    previous = {r["path"]: float(r["score"]) for r in read_csv(ROOT / "results/patchcore/scores.csv") if r["split"] == "test"}
    for r in all_rows:
        r["score_delta"] = r["score"] - baseline[r["path"]]
    write_csv(out / "scores.csv", all_rows)
    write_csv(out / "comparison.csv", summaries)
    max_difference = max(abs(baseline[p]-previous[p]) for p in baseline)
    save_json(out / "protocol.json", dict(factors=factors, threshold=threshold, distinct_images=len(tests),
              predictions=len(all_rows), baseline_max_score_difference=max_difference,
              note="Digital brightness before resize/normalization; fixed checkpoint and threshold; repeated images, not independent samples."))
    print("Maximum score difference at brightness factor 1.0:", max_difference)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for key in ["recall", "false_positive_rate", "image_auroc"]:
        ax.plot(factors, [r[key] for r in summaries], "o-", label=key)
    ax.set(xlabel="Brightness multiplier", ylabel="Metric", ylim=(-.03, 1.03))
    ax.legend()
    fig.savefig(out / "brightness_metrics.png", dpi=150)
    plt.close(fig)
    sample = open_rgb(DATA / "test/good/005.png")
    for factor in factors:
        ImageEnhance.Brightness(sample).enhance(factor).save(out / f"example_brightness_{factor:.2f}.png")


if __name__ == "__main__":
    main()
