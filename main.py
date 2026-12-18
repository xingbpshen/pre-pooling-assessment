"""Reproduce part of the paper's EQ1 to EQ4 results.

    python main.py features              # Waterbirds image features (once)
    python main.py eq1                   # EQ1 on Toy, MNIST-Bar and Waterbirds
    python main.py eq1 --setups toy      # a subset of setups
    python main.py eq2                   # EQ2 on Waterbirds
    python main.py eq3                   # EQ3 on Waterbirds
    python main.py eq4                   # EQ4 on Toy
    python main.py all                   # eq1 to eq4
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    feat = sub.add_parser("features", help="extract Waterbirds ResNet-50 features")
    feat.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    feat.add_argument("--batch-size", type=int, default=64)
    eq1 = sub.add_parser("eq1", help="help-vs-hurt AUROC")
    eq1.add_argument("--setups", default="toy,mnist,waterbirds", help="comma-separated: toy, mnist, waterbirds")
    sub.add_parser("eq2", help="pep-acc. on committed and abstained trials, Waterbirds")
    sub.add_parser("eq3", help="danger and over-caution vs k, Waterbirds")
    sub.add_parser("eq4", help="full score vs first-order term as n1 grows, Toy")
    sub.add_parser("all", help="eq1 to eq4")
    args = parser.parse_args()

    if args.command == "features":
        from experiments import extract_features
        extract_features.run(args.device, args.batch_size)
    if args.command in ("eq1", "all"):
        from experiments import eq1_auroc
        keys = [k.strip() for k in getattr(args, "setups", "toy,mnist,waterbirds").split(",") if k.strip()]
        eq1_auroc.run(keys)
    if args.command in ("eq2", "all"):
        from experiments import eq2_abstention
        eq2_abstention.run()
    if args.command in ("eq3", "all"):
        from experiments import eq3_failsafe
        eq3_failsafe.run()
    if args.command in ("eq4", "all"):
        from experiments import eq4_ablation
        eq4_ablation.run()


if __name__ == "__main__":
    main()
