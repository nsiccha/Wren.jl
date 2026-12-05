# PosteriorDB: ldaK2 (three_docs1200, three_men1, three_men2, three_men3) and ldaK5
# (prideprejudice_chapter, prideprejudice_paragraph).
module LDA

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

@wren function lda(K, M, w, doc, alpha, beta)
    # theta[:, m] is the topic distribution for document m
    @iid theta ~ WD.Dirichlet(alpha) size=M
    # phi[:, k] is the word distribution for topic k
    @iid phi ~ WD.Dirichlet(beta) size=K
    # P[v, m] is the probability of word v in document m
    P = phi * theta
    @batch for n in eachindex(w)
        @observe w[n] ~ WD.Categorical(P[:, doc[n]])
    end
    return nothing
end

function lda_model(posterior_name, K)
    pdb = PosteriorDB.database()
    data = PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, posterior_name)))
    # ldaK2 fixes both Dirichlet concentrations at one in its `transformed data` block.
    # ldaK5 reads them from the data as `alpha` and `beta` (0.1 for both Pride and
    # Prejudice datasets).
    alpha = haskey(data, "alpha") ? float.(data["alpha"]) : ones(K)
    beta = haskey(data, "beta") ? float.(data["beta"]) : ones(data["V"])
    return lda(K, data["M"], data["w"], data["doc"], alpha, beta)
end

const three_docs1200 = lda_model("three_docs1200-ldaK2", 2)
const three_men1 = lda_model("three_men1-ldaK2", 2)
const three_men2 = lda_model("three_men2-ldaK2", 2)
const three_men3 = lda_model("three_men3-ldaK2", 2)
const prideprejudice_chapter = lda_model("prideprejudice_chapter-ldaK5", 5)
const prideprejudice_paragraph = lda_model("prideprejudice_paragraph-ldaK5", 5)

end
