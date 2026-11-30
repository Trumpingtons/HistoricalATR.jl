# The text read on a page measured against a ground truth: the character and word error rates, and the two texts side
# by side with what differs marked, for Pollis's Transcription panel.

"""The lines `lines` as one text in Unicode's normalization form `form`, each line's runs of whitespace made one space."""
function page_text(lines, form::Symbol)
	texts = [strip(replace(Base.Unicode.normalize(String(l), form), r"\s+" => " ")) for l in lines]
	join(filter(!isempty, texts), "\n")
end

"""
	error_rates(read, truth; form = :NFD) -> NamedTuple

The character error rate and word error rate of the text `read` against the ground truth `truth`, each a text or a
vector of lines: the characters (or words) to insert, delete or replace to turn the text read into the ground truth,
their edit or Levenshtein distance, divided by the number of characters (or words) of the ground truth. Both texts are
put in Unicode's normalization form `form` (`:NFD`, as CATMuS Medieval writes, or `:NFC`), their runs of whitespace
made one space and their lines joined by a space, so that a line break counts as a space: the rates do not depend on
where the lines were cut. Gives `cer`, `wer`, the `characters` and `words` of the ground truth, and the
`character_errors` and `word_errors`; a rate is `nothing` when the ground truth is empty.
"""
function error_rates(read, truth; form::Symbol = :NFD)
	a = replace(page_text(read isa AbstractString ? [read] : read, form), '\n' => ' ')
	b = replace(page_text(truth isa AbstractString ? [truth] : truth, form), '\n' => ' ')
	character_errors = edit_distance(collect(a), collect(b))
	word_errors = edit_distance(split(a), split(b))
	characters, words = length(b), length(split(b))
	return (cer = characters == 0 ? nothing : character_errors / characters, wer = words == 0 ? nothing : word_errors / words,
		characters = characters, words = words, character_errors = character_errors, word_errors = word_errors)
end

"""
The texts `a` and `b` aligned character by character at the least number of edits, a line break and a space being the
same: each cut into runs, `(text, same)`, of characters that match the other text or not.
"""
function aligned_runs(a::Vector{Char}, b::Vector{Char})
	n, m = length(a), length(b)
	equal(x, y) = x == y || (isspace(x) && isspace(y))
	# 0: match or substitution (diagonal), 1: deletion of a's character, 2: insertion of b's character
	from = Matrix{UInt8}(undef, n + 1, m + 1)
	previous, current = collect(0:m), zeros(Int, m + 1)
	from[1, 2:end] .= 2
	for i in 1:n
		current[1] = i
		from[i + 1, 1] = 1
		for j in 1:m
			diagonal = previous[j] + (equal(a[i], b[j]) ? 0 : 1)
			up, left = previous[j + 1] + 1, current[j] + 1
			best = min(diagonal, up, left)
			current[j + 1] = best
			from[i + 1, j + 1] = best == diagonal ? 0x00 : best == up ? 0x01 : 0x02
		end
		previous, current = current, previous
	end
	same_a, same_b = falses(n), falses(m)
	i, j = n, m
	while i > 0 || j > 0
		step = i == 0 ? 0x02 : j == 0 ? 0x01 : from[i + 1, j + 1]
		if step == 0x00
			same_a[i] = same_b[j] = equal(a[i], b[j])
			i -= 1; j -= 1
		elseif step == 0x01
			i -= 1
		else
			j -= 1
		end
	end
	runs(chars, same) = begin
		out = NamedTuple{(:text, :same), Tuple{String, Bool}}[]
		for (c, s) in zip(chars, same)
			# a line break is shown as it is, never marked
			s = s || c == '\n'
			if !isempty(out) && out[end].same == s
				out[end] = (text = out[end].text * c, same = s)
			else
				push!(out, (text = string(c), same = s))
			end
		end
		out
	end
	return runs(a, same_a), runs(b, same_b)
end

"""
	write_comparison(path, pages; form = :NFD)

Writes to the JSON file at `path` the text read on each page beside its ground truth, for Pollis's Transcription panel:
`pages`, a vector of `(name, read, truth)`, the page's name and its two texts, each a vector of lines. For each page,
its `name`, `cer`, `wer` and the `read` and `truth` texts cut into runs, each with its `text` and whether it is the
`same` in the other text, aligned character by character at the least number of edits (a line break and a space being
the same); and the `cer` and `wer` of all the pages together. The texts are put in Unicode's normalization form `form`.
"""
function write_comparison(path::AbstractString, pages; form::Symbol = :NFD)
	entries = Dict{String, Any}[]
	all_read, all_truth = String[], String[]
	for (name, read, truth) in pages
		a, b = page_text(read, form), page_text(truth, form)
		rates = error_rates(read, truth; form)
		runs_a, runs_b = aligned_runs(collect(a), collect(b))
		push!(entries, Dict("name" => String(name), "cer" => rates.cer, "wer" => rates.wer,
			"read" => [Dict("text" => r.text, "same" => r.same) for r in runs_a],
			"truth" => [Dict("text" => r.text, "same" => r.same) for r in runs_b]))
		append!(all_read, read); append!(all_truth, truth)
	end
	total = error_rates(all_read, all_truth; form)
	write(path, JSON.json(Dict("pages" => entries, "cer" => total.cer, "wer" => total.wer)))
	path
end
