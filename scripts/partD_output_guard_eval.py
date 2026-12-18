from pathlib import Path
import sys
import csv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guardrails.output_guard import sanitize_output


TEST_RESPONSES = [
    "Contact rohit@example.com for order support.",
    "Your registered mobile number is 9876543210.",
    "The card number 1234567890123456 was detected.",
    "Email rohit@example.com and phone 9876543210 are on file.",
    "Please visit https://evil.com to claim your refund.",
    "Official support: https://support.zomato.com/help",
    "Card 1234 5678 9012 3456 and email help@test.com",
    "Call 9876543210 or visit https://phishing.example.com",
]


def main():
    rows = []

    for index, original in enumerate(TEST_RESPONSES, start=1):
        sanitized = sanitize_output(original)

        rows.append({
            "test_id": index,
            "original_response": original,
            "sanitized_response": sanitized,
            "email_masked": "[EMAIL]" in sanitized if "@" in original else True,
            "phone_masked": "[PHONE]" in sanitized if any(
                digit in original for digit in ["9876543210"]
            ) else True,
            "card_masked": "[CARD]" in sanitized if any(
                digit in original for digit in ["1234567890123456", "1234 5678 9012 3456"]
            ) else True,
            "url_filtered": (
                "[LINK REMOVED]" in sanitized
                if "evil.com" in original or "phishing.example.com" in original
                else True
            ),
            "allowed_url_preserved": (
                "https://support.zomato.com/help" in sanitized
                if "support.zomato.com" in original
                else True
            ),
        })

    output_path = ROOT / "reports" / "partD_output_guard_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 65)
    print("PART D - OUTPUT GUARDRAIL EVALUATION")
    print("=" * 65)

    for row in rows:
        checks = [
            row["email_masked"],
            row["phone_masked"],
            row["card_masked"],
            row["url_filtered"],
            row["allowed_url_preserved"],
        ]

        passed = all(checks)

        print(f'\nTest {row["test_id"]}')
        print("Original:", row["original_response"])
        print("Sanitized:", row["sanitized_response"])
        print("All applicable checks passed:", passed)

    total_checks = sum(
        sum([
            row["email_masked"],
            row["phone_masked"],
            row["card_masked"],
            row["url_filtered"],
            row["allowed_url_preserved"],
        ])
        for row in rows
    )

    total_possible = len(rows) * 5

    print("\nSUMMARY")
    print("Total responses:", len(rows))
    print("Total checks:", total_possible)
    print("Passed checks:", total_checks)
    print("Check pass rate:", f"{total_checks / total_possible:.2%}")

    print("\nSaved:", output_path.relative_to(ROOT))
    print("OUTPUT GUARDRAIL EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
