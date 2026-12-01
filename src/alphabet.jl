# The characters of a transcription: its text read from ALTO, PAGE or text files, and the characters counted in it
# listed with their code points, Unicode categories and kinds, in the REPL and as a JSON file Pollis shows.

"""
	transcription_text(path) -> String

The text of a transcription: the text of the lines of an ALTO or PAGE file, read with [`read_page`](@ref), or of a
`.txt` file as it is, or of every such file of the folder `path`, in the order of their names ([`page_files`](@ref)),
one line of the page to a line.
"""
function transcription_text(path::AbstractString)
	text(file) = endswith(lowercase(file), ".xml") ? join((line.text for line in read_page(file).lines), "\n") : read(file, String)
	join((text(file) for file in page_files(path; extensions = (".xml", ".txt"))), "\n")
end

"""
	count_characters(text, form = :NFD) -> Vector{Pair{Char, Int}}

The characters of `text` with how often each occurs, spaces left out, the most frequent first: the text put first in
Unicode's normalization form `form` (`:NFD`, a letter and its marks apart, so that é is e and the combining acute
accent; `:NFC`, as written together, é one character where Unicode has one; `:NFKD` or `:NFKC`, which also fold
look-alike variants, such as ſ into s; or `nothing`, the text as it is).
"""
function count_characters(text::AbstractString, form::Union{Symbol, Nothing} = :NFD)
	counts = Dict{Char, Int}()
	for character in (form === nothing ? text : Base.Unicode.normalize(text, form))
		isspace(character) || (counts[character] = get(counts, character, 0) + 1)
	end
	sort!(collect(counts); by = pair -> (-last(pair), first(pair)))
end

# What each kind of character is, from the first letter of its Unicode category
const CHARACTER_KINDS = Dict('L' => "letter", 'M' => "mark", 'N' => "digit", 'P' => "punctuation", 'S' => "sign")
# The characters of the Private Use Area, as those of the Medieval Unicode Font Initiative (MUFI) are, known by their
# kind and said in words in a note
const PRIVATE_USE_CHARACTERS = Dict('\uf1ac' => ("abbreviation", "Abbreviation sign, written like “;” or “3”: b3 for -bus, q3 for -que, s3 for sed (Medieval Unicode Font Initiative, MUFI)."))
const PRIVATE_USE_NOTE = "A character of private use, as those of the Medieval Unicode Font Initiative (MUFI) are: its meaning is given by the font, not by Unicode."

# Whether a normalization form puts a letter and its marks together, where Unicode has one character for them
composing(form) = form in (:NFC, :NFKC)
# The parts of a character Unicode has for a letter and its marks: the letter, then its marks; empty for any other
function composed_parts(character::Char)
	parts = collect(Base.Unicode.normalize(string(character), :NFD))
	length(parts) > 1 && any(part -> Base.Unicode.category_abbrev(part)[1] == 'M', parts) ? parts : Char[]
end
# A combining mark shown on a dotted circle, as a mark alone is written
mark_shown(character::Char) = Base.Unicode.category_abbrev(character)[1] == 'M' ? "◌" * character : string(character)
const MARK_APART_NOTE = "Unicode has no one character for the letter and this mark, so NFC leaves the mark apart."

"""
	character_kind(character; form = nothing) -> String

What `character` is, in a word or two, from its Unicode category: a letter, a mark (combining, over or under a
letter), a digit, punctuation, a sign or other; a character of the Private Use Area, as those of the Medieval Unicode
Font Initiative (MUFI) are, by its kind where known (an abbreviation), otherwise private use. Counted in a form that
puts a letter and its marks together (`:NFC` or `:NFKC`), a character Unicode has for a letter and its marks, as ã, is
a letter with mark. [`character_note`](@ref) says more of the characters that need it.
"""
function character_kind(character::Char; form::Union{Symbol, Nothing} = nothing)
	category = Base.Unicode.category_abbrev(character)
	category == "Co" && return haskey(PRIVATE_USE_CHARACTERS, character) ? first(PRIVATE_USE_CHARACTERS[character]) : "private use"
	composing(form) && category[1] == 'L' && !isempty(composed_parts(character)) && return "letter with mark"
	get(CHARACTER_KINDS, category[1], "other")
end

"""
	character_note(character; form = nothing) -> Union{String, Nothing}

What more there is to say of `character` than its kind ([`character_kind`](@ref)), in a sentence, or `nothing`: for a
character of the Private Use Area, what it stands for, where known, as the abbreviation sign U+F1AC of the Medieval
Unicode Font Initiative (MUFI) is. Counted in a form that puts a letter and its marks together (`:NFC` or `:NFKC`),
what a character of a letter and its marks is made of, as ã = a + ◌̃ (U+0303), and, for a mark, that it is left apart
where Unicode has no one character for the letter and the mark.
"""
function character_note(character::Char; form::Union{Symbol, Nothing} = nothing)
	category = Base.Unicode.category_abbrev(character)
	category == "Co" && return haskey(PRIVATE_USE_CHARACTERS, character) ? last(PRIVATE_USE_CHARACTERS[character]) : PRIVATE_USE_NOTE
	composing(form) || return nothing
	category[1] == 'M' && return replace(MARK_APART_NOTE, "NFC" => string(form))
	parts = composed_parts(character)
	isempty(parts) && return nothing
	string(character, " = ", join((part == parts[1] ? string(part) : string(mark_shown(part), " (", code_point(part), ")") for part in parts), " + "))
end

code_point(character::Char) = "U+" * uppercase(string(UInt32(character); base = 16, pad = 4))

# The notes of the characters of `wanted`, numbered N1, N2... in the order of the code points of the first character of
# each, characters with the same note sharing its number: the number of each character, and the notes in their order
function note_numbers(wanted; form::Union{Symbol, Nothing} = nothing)
	numbers, notes = Dict{Char, String}(), String[]
	for character in sort!([character for (character, _) in wanted])
		note = character_note(character; form)
		note === nothing && continue
		index = findfirst(==(note), notes)
		index === nothing && (push!(notes, note); index = length(notes))
		numbers[character] = "N$(index)"
	end
	numbers, notes
end

"""
	show_alphabet([io,] wanted; form = :NFD)

List the characters `wanted`, pairs of a character and its count as [`count_characters`](@ref) gives them, counted in
the normalization form `form`, one to a line: the character, its code point, its count, its kind
([`character_kind`](@ref)) and, for a character with a note ([`character_note`](@ref)), the note's number, N1, N2...
in the order of the code points, the notes listed after the characters. A combining mark is shown on a dotted circle,
and a character of private use, which a terminal's font cannot show, as a box.
"""
function show_alphabet(io::IO, wanted; form::Union{Symbol, Nothing} = :NFD)
	println(io, length(wanted), " characters", form === nothing ? "" : ", in $(form)", ":")
	numbers, notes = note_numbers(wanted; form)
	for (character, count) in wanted
		shown = Base.Unicode.category_abbrev(character) == "Co" ? "▯" : mark_shown(character)
		println(io, rpad(shown, 4), rpad(code_point(character), 10), rpad(count, 7), rpad(character_kind(character; form), 18), get(numbers, character, ""))
	end
	for (index, note) in enumerate(notes)
		marked = sort!([character for (character, number) in numbers if number == "N$(index)"])
		println(io, "N", index, ": ", length(marked) == 1 && Base.Unicode.category_abbrev(marked[1]) == "Co" ? string(code_point(marked[1]), ", ") : "", note)
	end
	any(((character, _),) -> Base.Unicode.category_abbrev(character) == "Co", wanted) &&
		println(io, "▯ A character of private use has no shape in the terminal's font; Pollis's windows show it in Junicode.")
	nothing
end
show_alphabet(wanted; form::Union{Symbol, Nothing} = :NFD) = show_alphabet(stdout, wanted; form)

"""
	write_alphabet(path, form => wanted, ...)
	write_alphabet(path, wanted; form = :NFD)

Write the characters `wanted` of one or more normalization forms, each pairs of a character and its count as
[`count_characters`](@ref) gives them, to the JSON file `path`: `forms`, each with its `form` (`"NFD"`, `"NFC"`...),
its `characters`, each with its `text`, `codepoints`, Unicode `category`, `kind` ([`character_kind`](@ref) in that
form, its first letter a capital), `note` ([`character_note`](@ref) in that form, or null) and `count`, in the order given, and `total`, the sum of
the counts. Pollis shows the file as a table to each form, side by side.
"""
function write_alphabet(path::AbstractString, forms::Pair...)
	isempty(forms) && throw(ArgumentError("write_alphabet: give at least one form => characters"))
	form_record((form, wanted)) = Dict{String, Any}("form" => form === nothing ? "" : string(form),
		"characters" => [Dict{String, Any}("text" => string(character), "codepoints" => [code_point(character)],
			"category" => Base.Unicode.category_abbrev(character), "kind" => uppercasefirst(character_kind(character; form)),
			"note" => character_note(character; form), "count" => count) for (character, count) in wanted],
		"total" => sum(last, wanted; init = 0))
	write(path, JSON.json(Dict("forms" => [form_record(pair) for pair in forms])))
	nothing
end
write_alphabet(path::AbstractString, wanted::AbstractVector; form::Union{Symbol, Nothing} = :NFD) = write_alphabet(path, form => wanted)
