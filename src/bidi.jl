# Ported from Kraken 7.2 (kraken/lib/bidi), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# The Unicode Bidirectional Algorithm (UAX #9) as Kraken 7.2 implements it in kraken.lib.bidi, after Unicode 17.0.0: a
# literal port, rule by rule, of Kraken's implementation, with its tables (bidi_data.jl). As in Kraken, the text is one
# paragraph (rule P1 is left out) and a combining mark is not put back after its letter once a run is reversed (rule L3
# is left out).
module Bidi

include("bidi_data.jl")

# the deepest explicit embedding (BD2) and the most open brackets kept (BD16)
const MAX_DEPTH = 125
const MAX_PAIRING_DEPTH = 63
const ISOLATE_INITIATORS = (:LRI, :RLI, :FSI)
const ISOLATES = (:LRI, :RLI, :FSI, :PDI)
const EXPLICIT_EMBEDDINGS = (:RLE, :LRE, :RLO, :LRO)
# the neutral and isolate formatting characters (NI)
const NEUTRALS = (:B, :S, :WS, :ON, :LRI, :RLI, :FSI, :PDI)
# the canonical equivalents of two brackets, for their pairing (N0)
const CANONICAL_BRACKETS = Dict{UInt32, UInt32}(0x3008 => 0x2329, 0x3009 => 0x232A)
# the level of a character that rule X9 removes
const REMOVED = -1

"""The bidirectional class of the code point `c`, as a symbol (`:L`, `:R`, `:AL`, `:EN`, `:NSM` and the others)."""
function bidi_class(c::UInt32)
	i = searchsortedlast(CLASS_FIRSTS, c)
	i >= 1 && c <= CLASS_LASTS[i] ? CLASSES[i] : :L
end

direction(level::Int) = isodd(level) ? :R : :L

"""
Rules P2 and P3: the level of the first strong character of `types[start:stop]`, 1 for a right-to-left one, else 0,
the characters between an isolate initiator and its PDI skipped.
"""
function first_strong_level(types::Vector{Symbol}, start::Int, stop::Int)
	depth = 0
	for i in start:stop
		t = types[i]
		if t in ISOLATE_INITIATORS
			depth += 1
		elseif t === :PDI
			depth > 0 && (depth -= 1)
		elseif depth == 0
			t === :L && return 0
			t in (:R, :AL) && return 1
		end
	end
	0
end

"""Rule BD9: the PDI of each isolate initiator (`nothing` when it has none), and the PDIs matched."""
function match_isolates(types::Vector{Symbol})
	matching = Dict{Int, Union{Int, Nothing}}()
	matched = Set{Int}()
	stack = Int[]
	for (i, t) in enumerate(types)
		if t in ISOLATE_INITIATORS
			push!(stack, i)
		elseif t === :PDI && !isempty(stack)
			initiator = pop!(stack)
			matching[initiator] = i
			push!(matched, i)
		end
	end
	for initiator in stack
		matching[initiator] = nothing
	end
	matching, matched
end

"""
Rules X1 to X9: the explicit embedding level of each character, `REMOVED` for those X9 removes (RLE, LRE, RLO, LRO,
PDF, BN); the directional overrides are written into `wtypes`.
"""
function explicit_levels(types::Vector{Symbol}, wtypes::Vector{Symbol}, matching, paragraph::Int)
	levels = fill(paragraph, length(types))
	# the embedding level, the directional override and the isolate status of each entry
	stack = Tuple{Int, Symbol, Bool}[(paragraph, :N, false)]
	overflow_isolates = overflow_embeddings = valid_isolates = 0
	for (i, t) in enumerate(types)
		if t in EXPLICIT_EMBEDDINGS
			# X2 to X5
			levels[i] = REMOVED
			top = stack[end][1]
			level = t in (:RLE, :RLO) ? (top + 1) | 1 : (top + 2) & ~1
			if level <= MAX_DEPTH && overflow_isolates == 0 && overflow_embeddings == 0
				push!(stack, (level, t === :RLO ? :R : t === :LRO ? :L : :N, false))
			elseif overflow_isolates == 0
				overflow_embeddings += 1
			end
		elseif t in ISOLATE_INITIATORS
			# X5a to X5c
			level, override, _ = stack[end]
			levels[i] = level
			override === :N || (wtypes[i] = override)
			rtl = if t === :FSI
				pdi = matching[i]
				first_strong_level(types, i + 1, pdi === nothing ? length(types) : pdi - 1) == 1
			else
				t === :RLI
			end
			inner = rtl ? (level + 1) | 1 : (level + 2) & ~1
			if inner <= MAX_DEPTH && overflow_isolates == 0 && overflow_embeddings == 0
				valid_isolates += 1
				push!(stack, (inner, :N, true))
			else
				overflow_isolates += 1
			end
		elseif t === :PDI
			# X6a
			if overflow_isolates > 0
				overflow_isolates -= 1
			elseif valid_isolates > 0
				overflow_embeddings = 0
				while !stack[end][3]
					pop!(stack)
				end
				pop!(stack)
				valid_isolates -= 1
			end
			level, override, _ = stack[end]
			levels[i] = level
			override === :N || (wtypes[i] = override)
		elseif t === :PDF
			# X7
			levels[i] = REMOVED
			if overflow_isolates == 0
				if overflow_embeddings > 0
					overflow_embeddings -= 1
				elseif !stack[end][3] && length(stack) > 1
					pop!(stack)
				end
			end
		elseif t === :B
			# X8
			levels[i] = paragraph
		elseif t === :BN
			levels[i] = REMOVED
		else
			# X6
			level, override, _ = stack[end]
			levels[i] = level
			override === :N || (wtypes[i] = override)
		end
	end
	levels
end

"""
Rules X10 and BD13: the isolating run sequences of the characters `keep` (those X9 keeps, in order), each with the
characters' indices and its sos and eos.
"""
function isolating_run_sequences(types::Vector{Symbol}, levels::Vector{Int}, keep::Vector{Int}, matching, matched,
		paragraph::Int)
	sequences = Tuple{Vector{Int}, Symbol, Symbol}[]
	isempty(keep) && return sequences
	# the level runs, in the order of the characters kept
	runs = Vector{Int}[]
	run_of = Dict{Int, Int}()
	for pos in keep
		if !isempty(runs) && levels[pos] == levels[runs[end][end]]
			push!(runs[end], pos)
		else
			push!(runs, [pos])
		end
		run_of[pos] = length(runs)
	end
	index = Dict(pos => k for (k, pos) in enumerate(keep))
	for run in runs
		# a run that starts with a matched PDI continues the sequence of its initiator
		types[run[1]] === :PDI && run[1] in matched && continue
		sequence = copy(run)
		while types[sequence[end]] in ISOLATE_INITIATORS && matching[sequence[end]] !== nothing
			append!(sequence, runs[run_of[matching[sequence[end]]]])
		end
		start, stop = sequence[1], sequence[end]
		k = index[start]
		before = k > 1 ? levels[keep[k - 1]] : paragraph
		sos = direction(max(levels[start], before))
		if types[stop] in ISOLATE_INITIATORS && matching[stop] === nothing
			after = paragraph
		else
			k = index[stop]
			after = k < length(keep) ? levels[keep[k + 1]] : paragraph
		end
		eos = direction(max(levels[stop], after))
		push!(sequences, (sequence, sos, eos))
	end
	sequences
end

"""Rules W1 to W7 over the isolating run sequence `sequence`."""
function resolve_weak!(wtypes::Vector{Symbol}, sequence::Vector{Int}, sos::Symbol, eos::Symbol)
	n = length(sequence)
	# W1: a non-spacing mark takes the class of the character before it
	previous = sos
	for pos in sequence
		wtypes[pos] === :NSM && (wtypes[pos] = previous in ISOLATES ? :ON : previous)
		previous = wtypes[pos]
	end
	# W2: a European number after an Arabic letter is an Arabic number
	strong = sos
	for pos in sequence
		wtypes[pos] === :EN && strong === :AL && (wtypes[pos] = :AN)
		wtypes[pos] in (:L, :R, :AL) && (strong = wtypes[pos])
	end
	# W3: an Arabic letter is right to left
	for pos in sequence
		wtypes[pos] === :AL && (wtypes[pos] = :R)
	end
	# W4: a single separator between two numbers of the same kind
	for k in 2:n - 1
		t, before, after = wtypes[sequence[k]], wtypes[sequence[k - 1]], wtypes[sequence[k + 1]]
		if t === :ES && before === :EN && after === :EN
			wtypes[sequence[k]] = :EN
		elseif t === :CS && before === after && before in (:EN, :AN)
			wtypes[sequence[k]] = before
		end
	end
	# W5: a sequence of terminators next to a European number is one too
	k = 1
	while k <= n
		if wtypes[sequence[k]] === :ET
			j = k
			while j <= n && wtypes[sequence[j]] === :ET
				j += 1
			end
			before = k > 1 ? wtypes[sequence[k - 1]] : sos
			after = j <= n ? wtypes[sequence[j]] : eos
			if before === :EN || after === :EN
				for m in k:j - 1
					wtypes[sequence[m]] = :EN
				end
			end
			k = j
		else
			k += 1
		end
	end
	# W6: the other separators and terminators are neutral
	for pos in sequence
		wtypes[pos] in (:ET, :ES, :CS) && (wtypes[pos] = :ON)
	end
	# W7: a European number after a left-to-right letter is left to right
	strong = sos
	for pos in sequence
		wtypes[pos] === :EN && strong === :L && (wtypes[pos] = :L)
		wtypes[pos] in (:L, :R) && (strong = wtypes[pos])
	end
	wtypes
end

"""The strong direction of the class `t` within rule N0, where numbers count as right to left, or `nothing`."""
n0_strong(t::Symbol) = t === :L ? :L : t in (:R, :EN, :AN) ? :R : nothing

"""Rule N0, with BD14 to BD16: the paired brackets of `sequence` resolved."""
function resolve_brackets!(wtypes::Vector{Symbol}, sequence::Vector{Int}, sos::Symbol, types::Vector{Symbol},
		codes::Vector{UInt32}, embedding::Symbol)
	# BD16: the pairs of brackets, by their places in the sequence
	stack = Tuple{UInt32, Int}[]
	pairs = Tuple{Int, Int}[]
	for (k, pos) in enumerate(sequence)
		wtypes[pos] === :ON || continue
		bracket = get(BRACKETS, codes[pos], nothing)
		bracket === nothing && continue
		if bracket[2]
			length(stack) == MAX_PAIRING_DEPTH && break
			push!(stack, (get(CANONICAL_BRACKETS, codes[pos], codes[pos]), k))
		else
			opener = get(CANONICAL_BRACKETS, bracket[1], bracket[1])
			for s in length(stack):-1:1
				if stack[s][1] == opener
					push!(pairs, (stack[s][2], k))
					resize!(stack, s - 1)
					break
				end
			end
		end
	end
	sort!(pairs)
	opposite = embedding === :R ? :L : :R
	for (open, close) in pairs
		# N0 b: a strong class of the embedding's direction inside the pair
		found_opposite = false
		resolved = nothing
		for k in open + 1:close - 1
			strong = n0_strong(wtypes[sequence[k]])
			if strong === embedding
				resolved = embedding
				break
			elseif strong !== nothing
				found_opposite = true
			end
		end
		if resolved === nothing
			# N0 d: no strong class inside
			found_opposite || continue
			# N0 c: only the opposite direction inside, resolved by the context before the pair
			context = sos
			for k in open - 1:-1:1
				strong = n0_strong(wtypes[sequence[k]])
				if strong !== nothing
					context = strong
					break
				end
			end
			resolved = context === opposite ? opposite : embedding
		end
		wtypes[sequence[open]] = resolved
		wtypes[sequence[close]] = resolved
		# the non-spacing marks after a bracket given a class take its class
		for b in (open, close)
			for k in b + 1:length(sequence)
				types[sequence[k]] === :NSM || break
				wtypes[sequence[k]] = resolved
			end
		end
	end
	wtypes
end

"""Rules N1 and N2: the sequences of neutral and isolate formatting characters of `sequence` resolved."""
function resolve_neutrals!(wtypes::Vector{Symbol}, sequence::Vector{Int}, sos::Symbol, eos::Symbol, embedding::Symbol)
	n = length(sequence)
	k = 1
	while k <= n
		if wtypes[sequence[k]] in NEUTRALS
			j = k
			while j <= n && wtypes[sequence[j]] in NEUTRALS
				j += 1
			end
			before = k > 1 ? wtypes[sequence[k - 1]] : sos
			after = j <= n ? wtypes[sequence[j]] : eos
			before in (:EN, :AN) && (before = :R)
			after in (:EN, :AN) && (after = :R)
			resolved = before === after ? before : embedding
			for m in k:j - 1
				wtypes[sequence[m]] = resolved
			end
			k = j
		else
			k += 1
		end
	end
	wtypes
end

"""
Rules X1 to L2 over a paragraph of characters of the classes `types` and the code points `codes`, at the paragraph
level `paragraph`: the resolved level of each character (`REMOVED` for those X9 removes), and the indices of the
characters kept in display order, from left to right.
"""
function resolve_levels(types::Vector{Symbol}, codes::Vector{UInt32}, paragraph::Int)
	wtypes = copy(types)
	matching, matched = match_isolates(types)
	levels = explicit_levels(types, wtypes, matching, paragraph)
	keep = [i for (i, level) in enumerate(levels) if level != REMOVED]
	for (sequence, sos, eos) in isolating_run_sequences(types, levels, keep, matching, matched, paragraph)
		embedding = direction(levels[sequence[1]])
		resolve_weak!(wtypes, sequence, sos, eos)
		resolve_brackets!(wtypes, sequence, sos, types, codes, embedding)
		resolve_neutrals!(wtypes, sequence, sos, eos, embedding)
	end
	# I1 and I2
	for pos in keep
		if isodd(levels[pos])
			wtypes[pos] === :R || (levels[pos] += 1)
		elseif wtypes[pos] === :R
			levels[pos] += 1
		elseif wtypes[pos] in (:EN, :AN)
			levels[pos] += 2
		end
	end
	# L1, on the characters' own classes
	reset = true
	for pos in Iterators.reverse(keep)
		if types[pos] in (:B, :S)
			levels[pos] = paragraph
			reset = true
		elseif types[pos] in (:WS, :LRI, :RLI, :FSI, :PDI)
			reset && (levels[pos] = paragraph)
		else
			reset = false
		end
	end
	# L2: from the highest level to the lowest odd one, each run at that level or above reversed
	visual = copy(keep)
	if !isempty(visual)
		highest = maximum(levels[pos] for pos in visual)
		odd = [levels[pos] for pos in visual if isodd(levels[pos])]
		if !isempty(odd)
			for level in highest:-1:minimum(odd)
				k = 1
				while k <= length(visual)
					if levels[visual[k]] >= level
						j = k
						while j <= length(visual) && levels[visual[j]] >= level
							j += 1
						end
						reverse!(visual, k, j - 1)
						k = j
					else
						k += 1
					end
				end
			end
		end
	end
	levels, visual
end

"""
	display_map(text, base_direction = nothing) -> (display, order)

`text` in logical order put in display order by the Unicode Bidirectional Algorithm, as Kraken's `get_display_map`
puts it: the text as one paragraph, its base direction `:L`, `:R` or, with `nothing`, that of its first strong
character (rules P2 and P3). `order` gives the index of each character of `display` among the characters of `text`. A
mirrored character in a right-to-left run is replaced by its mirror image (L4); the explicit directional formatting
characters and the characters of class BN are left out.
"""
function display_map(text::AbstractString, base_direction::Union{Nothing, Symbol} = nothing)
	base_direction in (nothing, :L, :R) || throw(ArgumentError("The base direction is :L, :R or nothing, not $(repr(base_direction))."))
	codes = UInt32[UInt32(c) for c in text]
	types = Symbol[bidi_class(c) for c in codes]
	paragraph = base_direction === nothing ? first_strong_level(types, 1, length(types)) : base_direction === :L ? 0 : 1
	levels, visual = resolve_levels(types, codes, paragraph)
	display = Char[]
	order = Int[]
	for k in visual
		types[k] in ISOLATES && continue
		c = codes[k]
		isodd(levels[k]) && (c = get(MIRRORED, c, c))
		push!(display, Char(c))
		push!(order, k)
	end
	String(display), order
end

"""`text` in logical order put in display order, as Kraken's `get_display` puts it (see [`display_map`](@ref))."""
display_order(text::AbstractString, base_direction::Union{Nothing, Symbol} = nothing) = first(display_map(text, base_direction))

end
