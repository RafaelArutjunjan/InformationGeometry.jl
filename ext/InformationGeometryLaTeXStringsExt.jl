module InformationGeometryLaTeXStringsExt

    using InformationGeometry, LaTeXStrings
    import InformationGeometry: latexstringFromSymbol

    # Names are stored as Symbols, which preserves any `$...$` math delimiters
    # produced by LaTeXStrings.jl but drops the LaTeXString type. Restore that
    # type for printing so MathTeXEngine and other LaTeX-aware text backends
    # typeset the math instead of showing literal dollar signs.
    function contains_latex_math(s::AbstractString)
        unescaped_dollars = 0;      escaped = false
        for c in s
            if escaped
                escaped = false
            elseif c == '\\'
                escaped = true
            elseif c == '$'
                unescaped_dollars += 1
                unescaped_dollars == 2 && return true
            end
        end;    false
    end

    latexstringFromSymbol(x::LaTeXString) = x
    latexstringFromSymbol(x::Symbol) = latexstringFromSymbol(string(x))
    function latexstringFromSymbol(x::AbstractString)
        s = String(x)
        contains_latex_math(s) ? LaTeXString(s) : s
    end
end
