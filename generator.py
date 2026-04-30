import re
import numpy as np


class Generator:
    def __init__(self):
        pass  # ❌ No GPT-2 anymore (not needed)

    # -------------------------------
    # Step 1: Calculation logic
    # -------------------------------
    def _calculate_if_needed(self, question, text):

        if isinstance(text, tuple):
            text = text[0]

        if not isinstance(text, str):
            return None

        nums = [
            float(n.replace(',', ''))
            for n in re.findall(r'[\d,]+\.?\d*', text)
            if n.replace('.', '', 1).replace(',', '').isdigit()
        ]

        q = question.lower()

        if any(w in q for w in ["growth", "increase", "change"]) and len(nums) >= 2:
            pct = ((nums[0] - nums[1]) / nums[1]) * 100 if nums[1] != 0 else 0
            return f"The growth observed is approximately {pct:.2f}% based on the document values."

        if "total" in q and nums:
            return f"The total sum of relevant values is {sum(nums):,.0f}."

        return None

    # -------------------------------
    # Step 2: Sentence scoring
    # -------------------------------
    def _score_sentences(self, sentences, question):

        q_words = set(re.findall(r'\w+', question.lower()))

        scores = []
        for sent in sentences:
            words = re.findall(r'\w+', sent.lower())

            overlap = len(q_words.intersection(words))

            # bonus for numbers (financial relevance)
            num_bonus = len(re.findall(r'\d+', sent))

            score = overlap * 2 + num_bonus

            scores.append(score)

        return scores

    # -------------------------------
    # Step 3: Clean text
    # -------------------------------
    def _clean_text(self, text):

        subs = {
            "remuneration": "pay",
            "commenced": "started",
            "liabilities": "debts",
            "significant": "important",
            "approximately": "about",
            "information": "data"
        }

        for word, simple in subs.items():
            text = re.sub(rf"\b{word}\b", simple, text, flags=re.IGNORECASE)

        return text

    # -------------------------------
    # MAIN GENERATE FUNCTION
    # -------------------------------
    def generate(self, question, retrieved_chunk):

        if isinstance(retrieved_chunk, tuple):
            retrieved_chunk = retrieved_chunk[0]

        if not retrieved_chunk:
            return "❌ No relevant information found in the document."

        # Step 1: Try calculation
        calc = self._calculate_if_needed(question, retrieved_chunk)
        if calc:
            return calc

        # Step 2: Clean text
        text = self._clean_text(retrieved_chunk)

        # Step 3: Sentence split
        sentences = re.split(r'(?<=[.!?]) +', text)

        if len(sentences) == 0:
            return "Could not extract meaningful content."

        # Step 4: Score sentences
        scores = self._score_sentences(sentences, question)

        # Step 5: Pick top sentences
        ranked = sorted(
            zip(sentences, scores),
            key=lambda x: x[1],
            reverse=True
        )

        top_sentences = [s for s, sc in ranked[:4] if sc > 0]

        if not top_sentences:
            top_sentences = sentences[:3]

        # Step 6: Build structured answer
        answer = " ".join(top_sentences)

        # Step 7: Final cleanup
        answer = re.sub(r'\s+', ' ', answer).strip()

        # Step 8: Ensure readable length
        if len(answer.split()) < 20:
            answer += " This information is based on the extracted financial document context."

        return answer