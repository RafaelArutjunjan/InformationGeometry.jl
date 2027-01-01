using InformationGeometry, Test

DS1 = DataSet([0,0.5], [1.,3.], [1.2,2.]);      DS2 = DataSet([1,1.5], [7.,8.1], [0.6,1.])
model(x, θ) = θ[1] * x + θ[2]
DM1 = DataModel(DS1, model);    DM = DataModel(join(DS1, DS2), model);      θ = MLE(DM) .+ [0.3,-0.2]

# Using likelihood of first half of data as prior for second half must be equivalent to joint fit, constant prior must not have any effect
for D in (DataModel(DS2, model, MLE(DM1), θ->loglikelihood(DM1, θ)), DataModel(Data(DM), model, MLE(DM1), θ->0.0))
    @test MLE(D) ≈ MLE(DM)  rtol=1e-6
    @test loglikelihood(D, θ) ≈ loglikelihood(DM, θ)
    @test Score(D, θ) ≈ Score(DM, θ)
    @test FisherMetric(D, θ) ≈ FisherMetric(DM, θ)
end
