// What a reply may look like, whatever the model prefers. With 2 bits a weight Qwen4 sometimes closes a tool call wrongly. It wrote
// </path> in place of </function>, found no way out, and repeated the file until the text was full.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

struct Form {
    static constexpr int CALL = 248058, CLOSED = 248059, SLASH = 510, OPEN = 27, SHUT = 29, LINE = 198, PARAMETER = 15704, FUNCTION = 1628;

    // The token after the first `n` of `text`, where the model wants `id`. Behind "</parameter>\n" in a tool call comes either
    // "<parameter=" or "</function>\n</tool_call>".
    static int next(const std::vector<int> &text, size_t n, int id) {
        constexpr int END_OF_ONE[] = {SLASH, PARAMETER, SHUT, LINE}, END_OF_CALL[] = {SLASH, FUNCTION, SHUT, LINE, CLOSED};
        for (size_t done = 0; done < std::size(END_OF_CALL) && n >= 4 + done; ++done) {
            const auto last = text.begin() + n - done;
            if (!std::equal(END_OF_ONE, END_OF_ONE + 4, last - 4) || !std::equal(END_OF_CALL, END_OF_CALL + done, last))
                continue;
            if (!in_call(text, n))
                return id;
            return !done && id == OPEN ? id : END_OF_CALL[done];
        }
        if (n >= 5 && text[n - 1] == OPEN && std::equal(END_OF_ONE, END_OF_ONE + 4, text.begin() + n - 5) && in_call(text, n))
            return PARAMETER;
        return id;
    }
    // Whether the last words are the same few hundred or fewer over and over: four times, and 200 words at least. Fewer than 12 may
    // be a table or a row of zeros, so those have to fill 600. It was 600 for all, and a reply wrote one wrong formula 18 times.
    static bool repeats(const std::vector<int> &words) {
        const auto over_and_over = [&](size_t each, size_t all) {
            return words.size() >= all && std::equal(words.end() - (all - each), words.end(), words.end() - all);
        };
        for (size_t each = 1; each <= 400; ++each) // The first that fits is the shortest, and not two rows of a table at once.
            if (over_and_over(each, std::max<size_t>(4 * each, 200)))
                return each >= 12 || over_and_over(each, 600);
        return false;
    }

    // What followed the last words of the text where they stood before, `most` words at most. The drafter sees only the last 4,096
    // tokens, and an agent repeats paths, calls and code from much earlier. On recorded chats the next word was right 8 or 9
    // times in 10 when eight words or more were the same, and every other time or less with fewer. Then the drafter knows better.
    static std::vector<int> copied(const std::vector<int> &text, size_t most) {
        constexpr size_t FEW = 8, MANY = 12;
        const size_t n = text.size();
        size_t best = FEW - 1, from = 0;
        for (size_t end = n - 1; n > FEW && end >= FEW && best < MANY; --end) { // The latest of the longest.
            if (text[end - 1] != text[n - 1] || text[end - 2] != text[n - 2])
                continue;
            size_t same = 2;
            while (same < MANY && same < end && text[end - 1 - same] == text[n - 1 - same])
                ++same;
            if (same > best)
                best = same, from = end;
        }
        if (!from)
            return {};
        most = std::min({most, n - from, best < MANY ? size_t(3) : most});
        return {text.begin() + from, text.begin() + from + most};
    }

  private:
    static bool in_call(const std::vector<int> &text, size_t n) {
        while (n-- > 0)
            if (text[n] == CALL || text[n] == CLOSED)
                return text[n] == CALL;
        return false;
    }
};
