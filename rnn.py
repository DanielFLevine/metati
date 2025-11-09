import torch
import torch.nn as nn
import numpy as np

from constants import DEVICE, POSALPHA, FREEZE_INPUT_WEIGHTS, FREEZE_OUTPUT_WEIGHTS, TURN_OFF_RECURRENT_WEIGHTS, FREEZE_VALUE_WEIGHTS, FREEZE_NEUROMODULATOR_WEIGHTS, SECONDMODULATOR

device = DEVICE

# Alpha configuration flags for different plasticity coefficient modes
POSALPHAINITONLY = False
VECTALPHA = False
SCALARALPHA = False
assert not (SCALARALPHA and VECTALPHA)  # One or the other

# RNN with plastic connections and neuromodulation ("DA").
# Plasticity only in the recurrent connections, for now.

class RetroModulRNN(nn.Module):
    def __init__(self, params):
        super(RetroModulRNN, self).__init__()
        # NOTE: 'outputsize' excludes the value and neuromodulator outputs!
        for paramname in ['outputsize', 'inputsize', 'hs', 'batch_size']:
            if paramname not in params.keys():
                raise KeyError("Must provide missing key in argument 'params': "+paramname)
        NBDA = 2  # 2 DA neurons, we  take the difference  - see below
        self.params = params
        self.activ = torch.tanh
        self.i2h = torch.nn.Linear(self.params['inputsize'], params['hs']).to(device)
        if FREEZE_INPUT_WEIGHTS:
            self.i2h.weight.requires_grad = False
            self.i2h.bias.requires_grad = False
        if TURN_OFF_RECURRENT_WEIGHTS:
            self.w = torch.zeros(params['hs'], params['hs'], requires_grad=False).to(device)
        else:   
            self.w =  torch.nn.Parameter((  (1.0 / np.sqrt(params['hs']))  * ( 2.0 * torch.rand(params['hs'], params['hs']) - 1.0) ).to(device), requires_grad=True)

        self.second_modulator = SECONDMODULATOR
        if SCALARALPHA:
            self.alpha =  .01 * (2.0 * torch.rand(1, 1) -1.0).to(device)  # # A single scalar, so all connections share the same single plasticity coefficient (still trained)
            if SECONDMODULATOR:
                self.beta =  .01 * (2.0 * torch.rand(1, 1) -1.0).to(device)  # # A single scalar, so all connections share the same single plasticity coefficient (still trained)
        elif VECTALPHA:
            self.alpha =  .01 * (2.0 * torch.rand(params['hs'], 1) -1.0).to(device)  # A column vector, so each neuron has a single plasticity coefficient applied to all its input connections
            if SECONDMODULATOR:
                self.beta =  .01 * (2.0 * torch.rand(params['hs'], 1) -1.0).to(device)  # A column vector, so each neuron has a single plasticity coefficient applied to all its input connections
        else:
            self.alpha =  .01 * (2.0 * torch.rand(params['hs'], params['hs']) -1.0).to(device)
            if SECONDMODULATOR:
                self.beta =  .01 * (2.0 * torch.rand(params['hs'], params['hs']) -1.0).to(device)
        if POSALPHA or  POSALPHAINITONLY:
            self.alpha = torch.abs(self.alpha)
            if SECONDMODULATOR:
                self.beta = torch.abs(self.beta)
        self.alpha =  torch.nn.Parameter(self.alpha, requires_grad=True)
        if SECONDMODULATOR:
            self.beta =  torch.nn.Parameter(self.beta, requires_grad=True)
        # self.etaet = torch.nn.Parameter((.5 * torch.ones(1)).to(device), requires_grad=True)  # Everyone has the same etaet
        self.etaet = torch.nn.Parameter((.7 * torch.ones(1)).to(device), requires_grad=True)  # Everyone has the same etaet
        # self.DAmult = torch.nn.Parameter((1.0 * torch.ones(1)).to(device), requires_grad=True)  # Everyone has the same DAmult
        self.nm1mult = torch.nn.Parameter((1.0 * torch.ones(1)).to(device), requires_grad=True)  # Everyone has the same nm1mult
        if SECONDMODULATOR:
            self.nm2mult = torch.nn.Parameter((1.0 * torch.ones(1)).to(device), requires_grad=True)  # Everyone has the same nm2mult
        # self.DAmult = .2
        self.h2nm1  = torch.nn.Linear(params['hs'], NBDA).to(device)      # nm1 output
        if SECONDMODULATOR:
            self.h2nm2 = torch.nn.Linear(params['hs'], NBDA).to(device)      # nm2 output
        if FREEZE_NEUROMODULATOR_WEIGHTS:
            self.h2nm1.weight.requires_grad = False
            self.h2nm1.bias.requires_grad = False
            if SECONDMODULATOR:
                self.h2nm2.weight.requires_grad = False
                self.h2nm2.bias.requires_grad = False
        self.h2o = torch.nn.Linear(params['hs'], self.params['outputsize']).to(device)  # Actual output
        if FREEZE_OUTPUT_WEIGHTS:
            self.h2o.weight.requires_grad = False
            self.h2o.bias.requires_grad = False
        self.h2v = torch.nn.Linear(params['hs'], 1).to(device)          # V prediction
        self.turn_off_recurrent_weights = TURN_OFF_RECURRENT_WEIGHTS
        if FREEZE_VALUE_WEIGHTS:
            self.h2v.weight.requires_grad = False
            self.h2v.bias.requires_grad = False

    def forward(self, inputs, hidden, et, pws):
        # pws is a dictionary of plastic weights, indexed by the name of the plastic weight layer
        apw = pws['alpha']
        if self.second_modulator:
            bpw = pws['beta']
        BATCHSIZE = inputs.shape[0]  #  self.params['batch_size']
        HS = self.params['hs']
        if self.second_modulator:
            assert apw.shape[0] == bpw.shape[0] == hidden.shape[0] == et.shape[0] == BATCHSIZE
        else:
            assert apw.shape[0] == hidden.shape[0] == et.shape[0] == BATCHSIZE
        # Multiplying inputs (i.e. current hidden  values) by the total recurrent weights, w
        hactiv = self.activ(self.i2h(inputs).view(BATCHSIZE, HS, 1) + torch.matmul(self.w + torch.mul(self.alpha, apw) + (torch.mul(self.beta, bpw) if self.second_modulator else 0),
                        hidden.view(BATCHSIZE, HS, 1))).view(BATCHSIZE, HS)
        activout = self.h2o(hactiv)  # Output layer. Pure linear, raw scores - will be softmaxed later
        valueout = self.h2v(hactiv)  # Value prediction

        # Now computing the Hebbian updates...

        # With batching, DAout is a matrix of size BS x 1
        nm1out = torch.tanh(self.h2nm1(hactiv))
        if self.second_modulator:
            nm2out = torch.tanh(self.h2nm2(hactiv))
        nm1scalar = self.nm1mult * (nm1out[:,0] - nm1out[:,1])[:,None] # DA output is the difference between two tanh neurons - allows negative, positive and easy stable 0 output (by jamming both neurons to max or min)
        if self.second_modulator:
            nm2scalar = self.nm2mult * (nm2out[:,0] - nm2out[:,1])[:,None] # DA output is the difference between two tanh neurons - allows negative, positive and easy stable 0 output (by jamming both neurons to max or min)


        # Eligibility trace gets stamped into the plastic weights  - gated by DAout
        deltapw1 = nm1scalar.view(BATCHSIZE,1,1) * et
        apw = apw + deltapw1
        if self.second_modulator:
            deltapw2 = nm2scalar.view(BATCHSIZE,1,1) * et
            bpw = bpw + deltapw2

        torch.clip_(apw, min=-50.0, max=50.0)
        if self.second_modulator:
            torch.clip_(bpw, min=-50.0, max=50.0)



        # Updating the eligibility trace - Hebbbian update with a simple decay
        # NOTE: the decay is for the eligibility trace, NOT the plastic weights (which never decay during a lifetime, i.e. an episode)
        deltaet =  torch.bmm(hactiv.view(BATCHSIZE, HS, 1), hidden.view(BATCHSIZE, 1, HS)) # batched outer product; at this point 'hactiv' is the output and 'hidden' is the input  (i.e. ativities from previous time step)
        # deltaet =  torch.bmm(hactiv.view(BATCHSIZE, HS, 1), hidden.view(BATCHSIZE, 1, HS)) -  et * hactiv[:, :, None] ** 2  # Oja's rule  (...? anyway, doesn't ensure stability with tanh and arbitrary damult / etaet)
        # deltaet =  torch.bmm(hactiv.view(BATCHSIZE, HS, 1), hidden.view(BATCHSIZE, 1, HS)) -   hactiv.view(BATCHSIZE, HS, 1) * et  # Instar rule (?)

        deltaet = torch.tanh(deltaet)

        et = (1 - self.etaet) * et + self.etaet *  deltaet
        # et =  deltaet

        hidden = hactiv
        if self.second_modulator:
            return activout, valueout, nm1scalar, nm2scalar, hidden, et, apw, bpw
        else:
            return activout, valueout, nm1scalar, hidden, et, apw




    def initialZeroET(self, mybs):
        return torch.zeros(mybs, self.params['hs'], self.params['hs'], requires_grad=False).to(device)

    def initialZeroPlasticWeights(self,  mybs):
        return torch.zeros(mybs, self.params['hs'], self.params['hs'] , requires_grad=False).to(device)
    def initialZeroState(self, mybs):
        return torch.zeros(mybs, self.params['hs'], requires_grad=False ).to(device)