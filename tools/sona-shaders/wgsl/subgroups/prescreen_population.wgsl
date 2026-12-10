struct type_6_ {
    member: array<f32>,
}

struct type_15_ {
    member: u32,
    member_1_: u32,
}

struct type_21_ {
    member: f32,
    member_1_: f32,
}

struct type_22_ {
    member: f32,
    member_1_: f32,
    member_2_: f32,
    member_3_: f32,
    member_4_: f32,
    member_5_: f32,
}

struct type_23_ {
    member: array<f32, 4>,
}

struct type_25_ {
    member: array<vec2<f32>>,
}

struct type_27_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: f32,
    member_5_: f32,
    member_6_: u32,
    member_7_: u32,
}

struct type_28_ {
    member: type_27_,
}

var<private> wg_id_1_: vec3<u32>;
var<private> lid_1_: u32;
var<private> sg_lid_1_: u32;
var<workgroup> scan_scratch: array<f32, 1536>;
@group(0) @binding(0) 
var<uniform> uniforms: type_28_;
@group(0) @binding(1) 
var<storage> input_audio: type_25_;
@group(0) @binding(2) 
var<storage> target_audio: type_25_;
@group(0) @binding(3) 
var<storage> seed_params: type_6_;
@group(0) @binding(4) 
var<storage, read_write> seed_losses: type_6_;
var<workgroup> err_scratch: array<f32, 256>;
var<workgroup> tgt_scratch: array<f32, 256>;

fn function_() {
    var phi_221_: u32;
    var phi_228_: u32;
    var phi_251_: u32;
    var phi_274_: bool;
    var phi_290_: bool;
    var phi_298_: vec2<f32>;
    var phi_10604_: bool;
    var phi_301_: type_15_;
    var phi_304_: f32;
    var phi_306_: f32;
    var phi_302_: type_15_;
    var phi_329_: type_15_;
    var phi_347_: u32;
    var phi_358_: u32;
    var phi_370_: u32;
    var phi_389_: u32;
    var phi_422_: f32;
    var phi_428_: f32;
    var phi_7545_: bool;
    var phi_596_: bool;
    var phi_602_: f32;
    var phi_603_: f32;
    var phi_522_: f32;
    var phi_524_: f32;
    var phi_525_: bool;
    var phi_545_: f32;
    var phi_604_: f32;
    var phi_605_: f32;
    var phi_7560_: bool;
    var phi_691_: bool;
    var phi_7620_: bool;
    var phi_656_: bool;
    var phi_697_: f32;
    var phi_698_: f32;
    var phi_699_: f32;
    var phi_700_: bool;
    var phi_716_: u32;
    var phi_734_: bool;
    var phi_751_: u32;
    var phi_769_: bool;
    var phi_786_: u32;
    var phi_804_: bool;
    var phi_821_: u32;
    var phi_839_: bool;
    var phi_856_: u32;
    var phi_874_: bool;
    var phi_891_: u32;
    var phi_909_: bool;
    var phi_7680_: bool;
    var phi_7740_: bool;
    var phi_7800_: bool;
    var phi_1500_: bool;
    var phi_1506_: f32;
    var phi_1507_: f32;
    var phi_1426_: f32;
    var phi_1428_: f32;
    var phi_1429_: bool;
    var phi_1508_: f32;
    var phi_1520_: u32;
    var phi_1538_: bool;
    var phi_1555_: u32;
    var phi_1573_: bool;
    var phi_1590_: u32;
    var phi_1608_: bool;
    var phi_1625_: u32;
    var phi_1643_: bool;
    var phi_1660_: u32;
    var phi_1784_: bool;
    var phi_1790_: f32;
    var phi_1791_: f32;
    var phi_1710_: f32;
    var phi_1712_: f32;
    var phi_1713_: bool;
    var phi_1733_: f32;
    var phi_1792_: f32;
    var phi_1804_: u32;
    var phi_1928_: bool;
    var phi_1934_: f32;
    var phi_1935_: f32;
    var phi_1854_: f32;
    var phi_1856_: f32;
    var phi_1857_: bool;
    var phi_1877_: f32;
    var phi_1936_: f32;
    var phi_1948_: u32;
    var phi_2072_: bool;
    var phi_2078_: f32;
    var phi_2079_: f32;
    var phi_1998_: f32;
    var phi_2000_: f32;
    var phi_2001_: bool;
    var phi_2021_: f32;
    var phi_2080_: f32;
    var phi_2092_: u32;
    var phi_2216_: bool;
    var phi_2222_: f32;
    var phi_2223_: f32;
    var phi_2142_: f32;
    var phi_2144_: f32;
    var phi_2145_: bool;
    var phi_2165_: f32;
    var phi_2224_: f32;
    var phi_2246_: type_22_;
    var phi_2306_: u32;
    var phi_2307_: u32;
    var phi_10400_: bool;
    var phi_2569_: u32;
    var phi_2570_: u32;
    var phi_10709_: bool;
    var phi_3112_: bool;
    var phi_3128_: bool;
    var phi_3136_: type_21_;
    var phi_3159_: type_22_;
    var phi_3219_: u32;
    var phi_3220_: u32;
    var phi_10724_: bool;
    var phi_3482_: u32;
    var phi_3483_: u32;
    var phi_10744_: bool;
    var phi_4025_: bool;
    var phi_4041_: bool;
    var phi_4049_: type_21_;
    var phi_4114_: type_15_;
    var phi_4117_: type_23_;
    var phi_4119_: type_23_;
    var phi_4115_: type_15_;
    var phi_4142_: type_15_;
    var phi_4195_: bool;
    var phi_4211_: bool;
    var phi_4227_: bool;
    var phi_4243_: bool;
    var phi_7860_: bool;
    var phi_7875_: bool;
    var phi_7890_: bool;
    var phi_7905_: bool;
    var phi_7920_: bool;
    var phi_7935_: bool;
    var phi_7950_: bool;
    var phi_7965_: bool;
    var phi_7980_: bool;
    var phi_7995_: bool;
    var phi_8010_: bool;
    var phi_8025_: bool;
    var phi_8040_: bool;
    var phi_8055_: bool;
    var phi_8070_: bool;
    var phi_8085_: bool;
    var phi_8100_: bool;
    var phi_8115_: bool;
    var phi_8130_: bool;
    var phi_8145_: bool;
    var phi_8160_: bool;
    var phi_8175_: bool;
    var phi_8190_: bool;
    var phi_8205_: bool;
    var phi_8220_: bool;
    var phi_8235_: bool;
    var phi_8250_: bool;
    var phi_8265_: bool;
    var phi_8280_: bool;
    var phi_8295_: bool;
    var phi_8310_: bool;
    var phi_8325_: bool;
    var phi_4650_: bool;
    var phi_4666_: bool;
    var phi_4682_: bool;
    var phi_4698_: bool;
    var phi_4720_: bool;
    var phi_4736_: bool;
    var phi_4752_: bool;
    var phi_4768_: bool;
    var phi_8340_: bool;
    var phi_8355_: bool;
    var phi_8370_: bool;
    var phi_8385_: bool;
    var phi_8400_: bool;
    var phi_8415_: bool;
    var phi_8430_: bool;
    var phi_8445_: bool;
    var phi_8460_: bool;
    var phi_8475_: bool;
    var phi_8490_: bool;
    var phi_8505_: bool;
    var phi_8520_: bool;
    var phi_8535_: bool;
    var phi_8550_: bool;
    var phi_8565_: bool;
    var phi_8580_: bool;
    var phi_8595_: bool;
    var phi_8610_: bool;
    var phi_8625_: bool;
    var phi_8640_: bool;
    var phi_8655_: bool;
    var phi_8670_: bool;
    var phi_8685_: bool;
    var phi_8700_: bool;
    var phi_8715_: bool;
    var phi_8730_: bool;
    var phi_8745_: bool;
    var phi_8760_: bool;
    var phi_8775_: bool;
    var phi_8790_: bool;
    var phi_8805_: bool;
    var phi_5175_: bool;
    var phi_5191_: bool;
    var phi_5207_: bool;
    var phi_5223_: bool;
    var phi_4118_: type_23_;
    var phi_4120_: type_23_;
    var phi_10759_: bool;
    var phi_11187_: bool;
    var phi_5311_: f32;
    var phi_5323_: f32;
    var phi_8820_: bool;
    var phi_8835_: bool;
    var phi_5361_: f32;
    var phi_5393_: f32;
    var phi_5422_: f32;
    var phi_5424_: f32;
    var phi_5425_: bool;
    var phi_5446_: f32;
    var phi_5448_: f32;
    var phi_5449_: bool;
    var phi_8850_: bool;
    var phi_8910_: bool;
    var phi_8970_: bool;
    var phi_9030_: bool;
    var phi_9090_: bool;
    var phi_9150_: bool;
    var phi_9210_: bool;
    var phi_9270_: bool;
    var phi_9330_: bool;
    var phi_9510_: bool;
    var phi_9570_: bool;
    var phi_9630_: bool;
    var phi_9690_: bool;
    var phi_9750_: bool;
    var phi_9810_: bool;
    var phi_9870_: bool;
    var phi_9930_: bool;
    var phi_9990_: bool;
    var phi_6727_: f32;
    var phi_6728_: f32;
    var phi_10965_: bool;
    var phi_305_: f32;
    var phi_307_: f32;
    var phi_10964_: bool;
    var phi_6742_: u32;
    var phi_6765_: bool;
    var phi_6781_: bool;
    var phi_6789_: vec2<f32>;
    var local: f32;
    var local_1_: f32;
    var local_2_: f32;
    var local_3_: f32;
    var phi_6806_: bool;
    var phi_6812_: f32;
    var phi_6833_: bool;
    var phi_6839_: f32;
    var local_4_: f32;
    var local_5_: f32;
    var phi_6858_: bool;
    var phi_6864_: f32;
    var phi_6875_: bool;
    var phi_6891_: bool;
    var phi_6929_: u32;
    var phi_6930_: u32;
    var phi_11196_: bool;
    var phi_6990_: bool;
    var phi_7008_: bool;
    var phi_7024_: bool;
    var phi_7054_: u32;
    var phi_7055_: u32;
    var phi_11223_: bool;
    var phi_7102_: bool;
    var phi_7142_: f32;
    var phi_7143_: bool;
    var phi_10170_: bool;
    var phi_7234_: bool;
    var phi_10230_: bool;
    var phi_7199_: bool;
    var phi_7240_: f32;
    var phi_7241_: f32;
    var phi_7242_: f32;
    var phi_7243_: bool;
    var phi_10290_: bool;
    var phi_7334_: bool;
    var phi_10350_: bool;
    var phi_7299_: bool;
    var phi_7340_: f32;
    var phi_7341_: f32;
    var phi_7342_: f32;
    var phi_7343_: bool;
    var phi_7361_: bool;
    var phi_7484_: bool;
    var phi_7490_: f32;
    var phi_7491_: f32;
    var phi_7410_: f32;
    var phi_7412_: f32;
    var phi_7413_: bool;
    var phi_7492_: f32;
    var phi_7507_: u32;

    switch bitcast<i32>(0u) {
        default: {
            let _e110_ = wg_id_1_;
            let _e111_ = lid_1_;
            let _e112_ = sg_lid_1_;
            let _e114_ = arrayLength((&input_audio.member));
            let _e116_ = arrayLength((&target_audio.member));
            let _e118_ = arrayLength((&seed_params.member));
            let _e120_ = arrayLength((&seed_losses.member));
            let _e126_ = uniforms.member.member;
            let _e128_ = select(1u, _e126_, (1u < _e126_));
            let _e131_ = uniforms.member.member_1_;
            let _e134_ = uniforms.member.member_2_;
            let _e136_ = select(1u, _e134_, (1u < _e134_));
            let _e139_ = uniforms.member.member_3_;
            if (_e131_ == 0u) {
                phi_221_ = 1u;
            } else {
                phi_221_ = (((_e131_ - 1u) >> bitcast<u32>(8i)) + 1u);
            }
            let _e148_ = phi_221_;
            let _e149_ = (_e110_.y * 256u);
            if (_e131_ > _e149_) {
                phi_228_ = (_e131_ - _e149_);
            } else {
                phi_228_ = 0u;
            }
            let _e153_ = phi_228_;
            let _e156_ = (_e149_ + _e111_);
            let _e157_ = (_e156_ < _e131_);
            let _e159_ = ((_e110_.z * _e131_) + _e156_);
            if _e157_ {
                if (_e114_ == 0u) {
                    phi_251_ = 0u;
                } else {
                    let _e161_ = (_e114_ - 1u);
                    phi_251_ = select(_e161_, _e159_, (_e159_ < _e161_));
                }
                let _e165_ = phi_251_;
                if (_e165_ < _e114_) {
                } else {
                    break;
                }
                let _e170_ = input_audio.member[_e165_].x;
                let _e174_ = input_audio.member[_e165_].y;
                let _e175_ = bitcast<u32>(_e170_);
                let _e176_ = (_e175_ & 2139095040u);
                if (_e176_ == 2139095040u) {
                    phi_274_ = true;
                } else {
                    phi_274_ = (_e176_ == 0u);
                }
                let _e180_ = phi_274_;
                let _e183_ = bitcast<u32>(_e174_);
                let _e184_ = (_e183_ & 2139095040u);
                if (_e184_ == 2139095040u) {
                    phi_290_ = true;
                } else {
                    phi_290_ = (_e184_ == 0u);
                }
                let _e188_ = phi_290_;
                phi_298_ = vec2<f32>(bitcast<f32>(select(_e175_, 0u, _e180_)), bitcast<f32>(select(_e183_, 0u, _e188_)));
            } else {
                phi_298_ = vec2<f32>(0f, 0f);
            }
            let _e193_ = phi_298_;
            phi_10604_ = false;
            phi_301_ = type_15_(0u, _e136_);
            phi_304_ = 0f;
            phi_306_ = 0f;
            loop {
                let _e196_ = phi_10604_;
                let _e198_ = phi_301_;
                let _e200_ = phi_304_;
                let _e202_ = phi_306_;
                local = _e202_;
                local_1_ = _e202_;
                local_2_ = _e200_;
                local_3_ = _e200_;
                local_4_ = _e202_;
                local_5_ = _e200_;
                if (_e198_.member < _e198_.member_1_) {
                    phi_302_ = type_15_((_e198_.member + 1u), _e198_.member_1_);
                    phi_329_ = type_15_(1u, _e198_.member);
                } else {
                    phi_302_ = _e198_;
                    phi_329_ = type_15_(0u, u32());
                }
                let _e215_ = phi_302_;
                let _e217_ = phi_329_;
                let _e221_ = (bitcast<i32>(_e217_.member) != 0i);
                if _e221_ {
                    if (_e128_ == 0u) {
                        phi_347_ = 0u;
                    } else {
                        let _e223_ = (_e128_ - 1u);
                        phi_347_ = select(_e223_, _e110_.x, (_e110_.x < _e223_));
                    }
                    let _e227_ = phi_347_;
                    if (_e118_ >= ((_e128_ * _e136_) * 16u)) {
                        phi_358_ = (((_e227_ * _e136_) + _e217_.member_1_) * 16u);
                    } else {
                        phi_358_ = (_e227_ * 16u);
                    }
                    let _e236_ = phi_358_;
                    let _e237_ = (_e118_ == 0u);
                    if _e237_ {
                        phi_370_ = 0u;
                    } else {
                        let _e238_ = (_e118_ - 1u);
                        phi_370_ = select(_e238_, _e236_, (_e236_ < _e238_));
                    }
                    let _e242_ = phi_370_;
                    if (_e242_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e246_ = seed_params.member[_e242_];
                    let _e247_ = (_e236_ + 1u);
                    if _e237_ {
                        phi_389_ = 0u;
                    } else {
                        let _e248_ = (_e118_ - 1u);
                        phi_389_ = select(_e248_, _e247_, (_e247_ < _e248_));
                    }
                    let _e252_ = phi_389_;
                    if (_e252_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e256_ = seed_params.member[_e252_];
                    let _e260_ = select(0.001f, _e246_, ((bitcast<u32>(_e246_) & 2139095040u) != 2139095040u));
                    if (_e260_ != _e260_) {
                        phi_422_ = 0.00001f;
                    } else {
                        let _e263_ = select(_e260_, 0.00001f, (_e260_ < 0.00001f));
                        phi_422_ = select(_e263_, 0.495f, (_e263_ > 0.495f));
                    }
                    let _e267_ = phi_422_;
                    let _e268_ = (_e267_ <= 0.25f);
                    if _e268_ {
                        phi_428_ = _e267_;
                    } else {
                        phi_428_ = (0.5f - _e267_);
                    }
                    let _e271_ = phi_428_;
                    let _e272_ = (3.1415927f * _e271_);
                    let _e273_ = (_e272_ * _e272_);
                    let _e284_ = (_e272_ * (1f + (_e273_ * (-0.16666667f + (_e273_ * (0.008333334f + (_e273_ * (-0.0001984127f + (_e273_ * (0.0000027557319f + (_e273_ * -0.000000025052108f)))))))))));
                    let _e294_ = (1f + (_e273_ * (-0.5f + (_e273_ * (0.041666668f + (_e273_ * (-0.0013888889f + (_e273_ * (0.000024801588f + (_e273_ * -0.0000002755732f))))))))));
                    let _e296_ = select(_e284_, _e294_, _e268_);
                    if (_e296_ != _e296_) {
                        phi_7545_ = true;
                    } else {
                        phi_7545_ = (0.000001f >= _e296_);
                    }
                    let _e300_ = phi_7545_;
                    let _e301_ = select(_e296_, 0.000001f, _e300_);
                    let _e304_ = bitcast<f32>((2129859011u - bitcast<u32>(_e301_)));
                    let _e308_ = (_e304_ + (_e304_ * (1f - (_e301_ * _e304_))));
                    let _e312_ = (_e308_ + (_e308_ * (1f - (_e301_ * _e308_))));
                    let _e317_ = (select(_e294_, _e284_, _e268_) * (_e312_ + (_e312_ * (1f - (_e301_ * _e312_)))));
                    let _e318_ = bitcast<u32>(_e256_);
                    let _e319_ = (_e318_ & 2139095040u);
                    if (_e319_ != 2139095040u) {
                        let _e321_ = (_e319_ == 2139095040u);
                        if _e321_ {
                            if ((_e318_ & 2147483647u) > 2139095040u) {
                                phi_524_ = f32();
                                phi_525_ = true;
                            } else {
                                let _e336_ = ((_e318_ & 2147483648u) == 0u);
                                if _e336_ {
                                    phi_522_ = 64f;
                                } else {
                                    phi_522_ = f32();
                                }
                                let _e338_ = phi_522_;
                                phi_524_ = _e338_;
                                phi_525_ = select(true, false, _e336_);
                            }
                            let _e341_ = phi_524_;
                            let _e343_ = phi_525_;
                            if _e343_ {
                                phi_545_ = 0.05f;
                            } else {
                                phi_545_ = _e341_;
                            }
                            let _e345_ = phi_545_;
                            phi_604_ = _e345_;
                        } else {
                            if (_e256_ < 0.05f) {
                                phi_603_ = 0.05f;
                            } else {
                                if (_e256_ > 64f) {
                                    phi_602_ = 64f;
                                } else {
                                    if _e321_ {
                                        phi_596_ = true;
                                    } else {
                                        phi_596_ = (_e319_ == 0u);
                                    }
                                    let _e326_ = phi_596_;
                                    phi_602_ = bitcast<f32>(select(_e318_, 0u, _e326_));
                                }
                                let _e330_ = phi_602_;
                                phi_603_ = _e330_;
                            }
                            let _e332_ = phi_603_;
                            phi_604_ = _e332_;
                        }
                        let _e347_ = phi_604_;
                        phi_605_ = _e347_;
                    } else {
                        phi_605_ = 0.70710677f;
                    }
                    let _e349_ = phi_605_;
                    if ((bitcast<u32>(_e349_) & 2139095040u) != 2139095040u) {
                        let _e353_ = (_e349_ <= 0f);
                        if _e353_ {
                            phi_698_ = f32();
                        } else {
                            if (_e349_ < 0.00001f) {
                                let _e385_ = (select(0.000000000000000000000001f, _e349_, (_e349_ > 0.000000000000000000000001f)) * 18446744000000000000f);
                                if (_e385_ != _e385_) {
                                    phi_7620_ = true;
                                } else {
                                    phi_7620_ = (0.000001f >= _e385_);
                                }
                                let _e389_ = phi_7620_;
                                let _e390_ = select(_e385_, 0.000001f, _e389_);
                                let _e393_ = bitcast<f32>((2129859011u - bitcast<u32>(_e390_)));
                                let _e397_ = (_e393_ + (_e393_ * (1f - (_e390_ * _e393_))));
                                let _e401_ = (_e397_ + (_e397_ * (1f - (_e390_ * _e397_))));
                                let _e407_ = bitcast<u32>(((_e401_ + (_e401_ * (1f - (_e390_ * _e401_)))) * 18446744000000000000f));
                                let _e408_ = (_e407_ & 2139095040u);
                                if (_e408_ == 2139095040u) {
                                    phi_656_ = true;
                                } else {
                                    phi_656_ = (_e408_ == 0u);
                                }
                                let _e412_ = phi_656_;
                                phi_697_ = bitcast<f32>(select(_e407_, 0u, _e412_));
                            } else {
                                if (_e349_ != _e349_) {
                                    phi_7560_ = true;
                                } else {
                                    phi_7560_ = (0.000001f >= _e349_);
                                }
                                let _e358_ = phi_7560_;
                                let _e359_ = select(_e349_, 0.000001f, _e358_);
                                let _e362_ = bitcast<f32>((2129859011u - bitcast<u32>(_e359_)));
                                let _e366_ = (_e362_ + (_e362_ * (1f - (_e359_ * _e362_))));
                                let _e370_ = (_e366_ + (_e366_ * (1f - (_e359_ * _e366_))));
                                let _e375_ = bitcast<u32>((_e370_ + (_e370_ * (1f - (_e359_ * _e370_)))));
                                let _e376_ = (_e375_ & 2139095040u);
                                if (_e376_ == 2139095040u) {
                                    phi_691_ = true;
                                } else {
                                    phi_691_ = (_e376_ == 0u);
                                }
                                let _e380_ = phi_691_;
                                phi_697_ = bitcast<f32>(select(_e375_, 0u, _e380_));
                            }
                            let _e416_ = phi_697_;
                            phi_698_ = _e416_;
                        }
                        let _e418_ = phi_698_;
                        phi_699_ = _e418_;
                        phi_700_ = _e353_;
                    } else {
                        phi_699_ = f32();
                        phi_700_ = true;
                    }
                    let _e420_ = phi_699_;
                    let _e422_ = phi_700_;
                    let _e423_ = select(_e420_, 0f, _e422_);
                    let _e424_ = (_e236_ + 6u);
                    if _e237_ {
                        phi_716_ = 0u;
                    } else {
                        let _e425_ = (_e118_ - 1u);
                        phi_716_ = select(_e425_, _e424_, (_e424_ < _e425_));
                    }
                    let _e429_ = phi_716_;
                    if (_e429_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e433_ = seed_params.member[_e429_];
                    let _e434_ = bitcast<u32>(_e433_);
                    let _e435_ = (_e434_ & 2139095040u);
                    if (_e435_ == 2139095040u) {
                        phi_734_ = true;
                    } else {
                        phi_734_ = (_e435_ == 0u);
                    }
                    let _e439_ = phi_734_;
                    let _e441_ = bitcast<f32>(select(_e434_, 0u, _e439_));
                    let _e442_ = (_e236_ + 7u);
                    if _e237_ {
                        phi_751_ = 0u;
                    } else {
                        let _e443_ = (_e118_ - 1u);
                        phi_751_ = select(_e443_, _e442_, (_e442_ < _e443_));
                    }
                    let _e447_ = phi_751_;
                    if (_e447_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e451_ = seed_params.member[_e447_];
                    let _e452_ = bitcast<u32>(_e451_);
                    let _e453_ = (_e452_ & 2139095040u);
                    if (_e453_ == 2139095040u) {
                        phi_769_ = true;
                    } else {
                        phi_769_ = (_e453_ == 0u);
                    }
                    let _e457_ = phi_769_;
                    let _e459_ = bitcast<f32>(select(_e452_, 0u, _e457_));
                    let _e460_ = (_e236_ + 8u);
                    if _e237_ {
                        phi_786_ = 0u;
                    } else {
                        let _e461_ = (_e118_ - 1u);
                        phi_786_ = select(_e461_, _e460_, (_e460_ < _e461_));
                    }
                    let _e465_ = phi_786_;
                    if (_e465_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e469_ = seed_params.member[_e465_];
                    let _e470_ = bitcast<u32>(_e469_);
                    let _e471_ = (_e470_ & 2139095040u);
                    if (_e471_ == 2139095040u) {
                        phi_804_ = true;
                    } else {
                        phi_804_ = (_e471_ == 0u);
                    }
                    let _e475_ = phi_804_;
                    let _e477_ = bitcast<f32>(select(_e470_, 0u, _e475_));
                    let _e478_ = (_e236_ + 9u);
                    if _e237_ {
                        phi_821_ = 0u;
                    } else {
                        let _e479_ = (_e118_ - 1u);
                        phi_821_ = select(_e479_, _e478_, (_e478_ < _e479_));
                    }
                    let _e483_ = phi_821_;
                    if (_e483_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e487_ = seed_params.member[_e483_];
                    let _e488_ = bitcast<u32>(_e487_);
                    let _e489_ = (_e488_ & 2139095040u);
                    if (_e489_ == 2139095040u) {
                        phi_839_ = true;
                    } else {
                        phi_839_ = (_e489_ == 0u);
                    }
                    let _e493_ = phi_839_;
                    let _e495_ = bitcast<f32>(select(_e488_, 0u, _e493_));
                    let _e496_ = (_e236_ + 10u);
                    if _e237_ {
                        phi_856_ = 0u;
                    } else {
                        let _e497_ = (_e118_ - 1u);
                        phi_856_ = select(_e497_, _e496_, (_e496_ < _e497_));
                    }
                    let _e501_ = phi_856_;
                    if (_e501_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e505_ = seed_params.member[_e501_];
                    let _e506_ = bitcast<u32>(_e505_);
                    let _e507_ = (_e506_ & 2139095040u);
                    if (_e507_ == 2139095040u) {
                        phi_874_ = true;
                    } else {
                        phi_874_ = (_e507_ == 0u);
                    }
                    let _e511_ = phi_874_;
                    let _e513_ = bitcast<f32>(select(_e506_, 0u, _e511_));
                    let _e514_ = (_e236_ + 11u);
                    if _e237_ {
                        phi_891_ = 0u;
                    } else {
                        let _e515_ = (_e118_ - 1u);
                        phi_891_ = select(_e515_, _e514_, (_e514_ < _e515_));
                    }
                    let _e519_ = phi_891_;
                    if (_e519_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e523_ = seed_params.member[_e519_];
                    let _e524_ = bitcast<u32>(_e523_);
                    let _e525_ = (_e524_ & 2139095040u);
                    if (_e525_ == 2139095040u) {
                        phi_909_ = true;
                    } else {
                        phi_909_ = (_e525_ == 0u);
                    }
                    let _e529_ = phi_909_;
                    let _e531_ = bitcast<f32>(select(_e524_, 0u, _e529_));
                    let _e537_ = select(select(select(0f, 0.999995f, (0.999995f <= _e441_)), _e441_, (_e441_ <= 0.999995f)), 0f, (_e441_ <= 0f));
                    let _e543_ = select(select(select(0f, 1f, (1f <= _e459_)), _e459_, (_e459_ <= 1f)), 0f, (_e459_ <= 0f));
                    let _e555_ = select(select(select(0f, 64f, (64f <= _e495_)), _e495_, (_e495_ <= 64f)), 0f, (_e495_ <= 0f));
                    let _e561_ = select(select(select(0f, 1f, (1f <= _e513_)), _e513_, (_e513_ <= 1f)), 0f, (_e513_ <= 0f));
                    let _e567_ = select(select(select(0f, 1f, (1f <= _e531_)), _e531_, (_e531_ <= 1f)), 0f, (_e531_ <= 0f));
                    if (_e423_ != _e423_) {
                        phi_7680_ = true;
                    } else {
                        phi_7680_ = (0f >= _e423_);
                    }
                    let _e571_ = phi_7680_;
                    let _e572_ = select(_e423_, 0f, _e571_);
                    if (_e317_ != _e317_) {
                        phi_7740_ = true;
                    } else {
                        phi_7740_ = (0.00001f >= _e317_);
                    }
                    let _e576_ = phi_7740_;
                    let _e577_ = select(_e317_, 0.00001f, _e576_);
                    if (_e572_ != _e572_) {
                        phi_7800_ = true;
                    } else {
                        phi_7800_ = (0f >= _e572_);
                    }
                    let _e581_ = phi_7800_;
                    let _e585_ = (1f + (_e577_ * (_e577_ + select(_e572_, 0f, _e581_))));
                    let _e588_ = bitcast<f32>((2129859011u - bitcast<u32>(_e585_)));
                    let _e592_ = (_e588_ + (_e588_ * (1f - (_e585_ * _e588_))));
                    let _e596_ = (_e592_ + (_e592_ * (1f - (_e585_ * _e592_))));
                    let _e597_ = (_e577_ * _e596_);
                    let _e598_ = (_e577_ * _e597_);
                    let _e599_ = (_e317_ + _e317_);
                    let _e600_ = bitcast<u32>(_e599_);
                    let _e601_ = (_e600_ & 2139095040u);
                    let _e602_ = (_e601_ == 2139095040u);
                    if _e602_ {
                        if ((_e600_ & 2147483647u) > 2139095040u) {
                            phi_1428_ = f32();
                            phi_1429_ = true;
                        } else {
                            let _e617_ = ((_e600_ & 2147483648u) == 0u);
                            if _e617_ {
                                phi_1426_ = 128f;
                            } else {
                                phi_1426_ = f32();
                            }
                            let _e619_ = phi_1426_;
                            phi_1428_ = _e619_;
                            phi_1429_ = select(true, false, _e617_);
                        }
                        let _e622_ = phi_1428_;
                        let _e624_ = phi_1429_;
                        phi_1508_ = select(_e622_, 0f, _e624_);
                    } else {
                        if (_e599_ < 0f) {
                            phi_1507_ = 0f;
                        } else {
                            if (_e599_ > 128f) {
                                phi_1506_ = 128f;
                            } else {
                                if _e602_ {
                                    phi_1500_ = true;
                                } else {
                                    phi_1500_ = (_e601_ == 0u);
                                }
                                let _e607_ = phi_1500_;
                                phi_1506_ = bitcast<f32>(select(_e600_, 0u, _e607_));
                            }
                            let _e611_ = phi_1506_;
                            phi_1507_ = _e611_;
                        }
                        let _e613_ = phi_1507_;
                        phi_1508_ = _e613_;
                    }
                    let _e627_ = phi_1508_;
                    let _e628_ = (_e236_ + 2u);
                    if _e237_ {
                        phi_1520_ = 0u;
                    } else {
                        let _e629_ = (_e118_ - 1u);
                        phi_1520_ = select(_e629_, _e628_, (_e628_ < _e629_));
                    }
                    let _e633_ = phi_1520_;
                    if (_e633_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e637_ = seed_params.member[_e633_];
                    let _e638_ = bitcast<u32>(_e637_);
                    let _e639_ = (_e638_ & 2139095040u);
                    if (_e639_ == 2139095040u) {
                        phi_1538_ = true;
                    } else {
                        phi_1538_ = (_e639_ == 0u);
                    }
                    let _e643_ = phi_1538_;
                    let _e645_ = bitcast<f32>(select(_e638_, 0u, _e643_));
                    let _e646_ = (_e236_ + 3u);
                    if _e237_ {
                        phi_1555_ = 0u;
                    } else {
                        let _e647_ = (_e118_ - 1u);
                        phi_1555_ = select(_e647_, _e646_, (_e646_ < _e647_));
                    }
                    let _e651_ = phi_1555_;
                    if (_e651_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e655_ = seed_params.member[_e651_];
                    let _e656_ = bitcast<u32>(_e655_);
                    let _e657_ = (_e656_ & 2139095040u);
                    if (_e657_ == 2139095040u) {
                        phi_1573_ = true;
                    } else {
                        phi_1573_ = (_e657_ == 0u);
                    }
                    let _e661_ = phi_1573_;
                    let _e663_ = bitcast<f32>(select(_e656_, 0u, _e661_));
                    let _e664_ = (_e236_ + 4u);
                    if _e237_ {
                        phi_1590_ = 0u;
                    } else {
                        let _e665_ = (_e118_ - 1u);
                        phi_1590_ = select(_e665_, _e664_, (_e664_ < _e665_));
                    }
                    let _e669_ = phi_1590_;
                    if (_e669_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e673_ = seed_params.member[_e669_];
                    let _e674_ = bitcast<u32>(_e673_);
                    let _e675_ = (_e674_ & 2139095040u);
                    if (_e675_ == 2139095040u) {
                        phi_1608_ = true;
                    } else {
                        phi_1608_ = (_e675_ == 0u);
                    }
                    let _e679_ = phi_1608_;
                    let _e681_ = bitcast<f32>(select(_e674_, 0u, _e679_));
                    let _e682_ = (_e236_ + 5u);
                    if _e237_ {
                        phi_1625_ = 0u;
                    } else {
                        let _e683_ = (_e118_ - 1u);
                        phi_1625_ = select(_e683_, _e682_, (_e682_ < _e683_));
                    }
                    let _e687_ = phi_1625_;
                    if (_e687_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e691_ = seed_params.member[_e687_];
                    let _e692_ = bitcast<u32>(_e691_);
                    let _e693_ = (_e692_ & 2139095040u);
                    if (_e693_ == 2139095040u) {
                        phi_1643_ = true;
                    } else {
                        phi_1643_ = (_e693_ == 0u);
                    }
                    let _e697_ = phi_1643_;
                    let _e699_ = bitcast<f32>(select(_e692_, 0u, _e697_));
                    let _e700_ = (_e236_ + 12u);
                    if _e237_ {
                        phi_1660_ = 0u;
                    } else {
                        let _e701_ = (_e118_ - 1u);
                        phi_1660_ = select(_e701_, _e700_, (_e700_ < _e701_));
                    }
                    let _e705_ = phi_1660_;
                    if (_e705_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e709_ = seed_params.member[_e705_];
                    let _e710_ = bitcast<u32>(_e709_);
                    let _e711_ = (_e710_ & 2139095040u);
                    let _e712_ = (_e711_ == 2139095040u);
                    if _e712_ {
                        if ((_e710_ & 2147483647u) > 2139095040u) {
                            phi_1712_ = f32();
                            phi_1713_ = true;
                        } else {
                            let _e727_ = ((_e710_ & 2147483648u) == 0u);
                            if _e727_ {
                                phi_1710_ = 1f;
                            } else {
                                phi_1710_ = f32();
                            }
                            let _e729_ = phi_1710_;
                            phi_1712_ = _e729_;
                            phi_1713_ = select(true, false, _e727_);
                        }
                        let _e732_ = phi_1712_;
                        let _e734_ = phi_1713_;
                        if _e734_ {
                            phi_1733_ = -1f;
                        } else {
                            phi_1733_ = _e732_;
                        }
                        let _e736_ = phi_1733_;
                        phi_1792_ = _e736_;
                    } else {
                        if (_e709_ < -1f) {
                            phi_1791_ = -1f;
                        } else {
                            if (_e709_ > 1f) {
                                phi_1790_ = 1f;
                            } else {
                                if _e712_ {
                                    phi_1784_ = true;
                                } else {
                                    phi_1784_ = (_e711_ == 0u);
                                }
                                let _e717_ = phi_1784_;
                                phi_1790_ = bitcast<f32>(select(_e710_, 0u, _e717_));
                            }
                            let _e721_ = phi_1790_;
                            phi_1791_ = _e721_;
                        }
                        let _e723_ = phi_1791_;
                        phi_1792_ = _e723_;
                    }
                    let _e738_ = phi_1792_;
                    let _e739_ = (_e236_ + 13u);
                    if _e237_ {
                        phi_1804_ = 0u;
                    } else {
                        let _e740_ = (_e118_ - 1u);
                        phi_1804_ = select(_e740_, _e739_, (_e739_ < _e740_));
                    }
                    let _e744_ = phi_1804_;
                    if (_e744_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e748_ = seed_params.member[_e744_];
                    let _e749_ = bitcast<u32>(_e748_);
                    let _e750_ = (_e749_ & 2139095040u);
                    let _e751_ = (_e750_ == 2139095040u);
                    if _e751_ {
                        if ((_e749_ & 2147483647u) > 2139095040u) {
                            phi_1856_ = f32();
                            phi_1857_ = true;
                        } else {
                            let _e766_ = ((_e749_ & 2147483648u) == 0u);
                            if _e766_ {
                                phi_1854_ = 4f;
                            } else {
                                phi_1854_ = f32();
                            }
                            let _e768_ = phi_1854_;
                            phi_1856_ = _e768_;
                            phi_1857_ = select(true, false, _e766_);
                        }
                        let _e771_ = phi_1856_;
                        let _e773_ = phi_1857_;
                        if _e773_ {
                            phi_1877_ = -4f;
                        } else {
                            phi_1877_ = _e771_;
                        }
                        let _e775_ = phi_1877_;
                        phi_1936_ = _e775_;
                    } else {
                        if (_e748_ < -4f) {
                            phi_1935_ = -4f;
                        } else {
                            if (_e748_ > 4f) {
                                phi_1934_ = 4f;
                            } else {
                                if _e751_ {
                                    phi_1928_ = true;
                                } else {
                                    phi_1928_ = (_e750_ == 0u);
                                }
                                let _e756_ = phi_1928_;
                                phi_1934_ = bitcast<f32>(select(_e749_, 0u, _e756_));
                            }
                            let _e760_ = phi_1934_;
                            phi_1935_ = _e760_;
                        }
                        let _e762_ = phi_1935_;
                        phi_1936_ = _e762_;
                    }
                    let _e777_ = phi_1936_;
                    let _e778_ = (_e236_ + 14u);
                    if _e237_ {
                        phi_1948_ = 0u;
                    } else {
                        let _e779_ = (_e118_ - 1u);
                        phi_1948_ = select(_e779_, _e778_, (_e778_ < _e779_));
                    }
                    let _e783_ = phi_1948_;
                    if (_e783_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e787_ = seed_params.member[_e783_];
                    let _e788_ = bitcast<u32>(_e787_);
                    let _e789_ = (_e788_ & 2139095040u);
                    let _e790_ = (_e789_ == 2139095040u);
                    if _e790_ {
                        if ((_e788_ & 2147483647u) > 2139095040u) {
                            phi_2000_ = f32();
                            phi_2001_ = true;
                        } else {
                            let _e805_ = ((_e788_ & 2147483648u) == 0u);
                            if _e805_ {
                                phi_1998_ = 64f;
                            } else {
                                phi_1998_ = f32();
                            }
                            let _e807_ = phi_1998_;
                            phi_2000_ = _e807_;
                            phi_2001_ = select(true, false, _e805_);
                        }
                        let _e810_ = phi_2000_;
                        let _e812_ = phi_2001_;
                        if _e812_ {
                            phi_2021_ = -64f;
                        } else {
                            phi_2021_ = _e810_;
                        }
                        let _e814_ = phi_2021_;
                        phi_2080_ = _e814_;
                    } else {
                        if (_e787_ < -64f) {
                            phi_2079_ = -64f;
                        } else {
                            if (_e787_ > 64f) {
                                phi_2078_ = 64f;
                            } else {
                                if _e790_ {
                                    phi_2072_ = true;
                                } else {
                                    phi_2072_ = (_e789_ == 0u);
                                }
                                let _e795_ = phi_2072_;
                                phi_2078_ = bitcast<f32>(select(_e788_, 0u, _e795_));
                            }
                            let _e799_ = phi_2078_;
                            phi_2079_ = _e799_;
                        }
                        let _e801_ = phi_2079_;
                        phi_2080_ = _e801_;
                    }
                    let _e816_ = phi_2080_;
                    let _e817_ = (_e236_ + 15u);
                    if _e237_ {
                        phi_2092_ = 0u;
                    } else {
                        let _e818_ = (_e118_ - 1u);
                        phi_2092_ = select(_e818_, _e817_, (_e817_ < _e818_));
                    }
                    let _e822_ = phi_2092_;
                    if (_e822_ < _e118_) {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e826_ = seed_params.member[_e822_];
                    let _e827_ = bitcast<u32>(_e826_);
                    let _e828_ = (_e827_ & 2139095040u);
                    let _e829_ = (_e828_ == 2139095040u);
                    if _e829_ {
                        if ((_e827_ & 2147483647u) > 2139095040u) {
                            phi_2144_ = f32();
                            phi_2145_ = true;
                        } else {
                            let _e844_ = ((_e827_ & 2147483648u) == 0u);
                            if _e844_ {
                                phi_2142_ = 64f;
                            } else {
                                phi_2142_ = f32();
                            }
                            let _e846_ = phi_2142_;
                            phi_2144_ = _e846_;
                            phi_2145_ = select(true, false, _e844_);
                        }
                        let _e849_ = phi_2144_;
                        let _e851_ = phi_2145_;
                        if _e851_ {
                            phi_2165_ = -64f;
                        } else {
                            phi_2165_ = _e849_;
                        }
                        let _e853_ = phi_2165_;
                        phi_2224_ = _e853_;
                    } else {
                        if (_e826_ < -64f) {
                            phi_2223_ = -64f;
                        } else {
                            if (_e826_ > 64f) {
                                phi_2222_ = 64f;
                            } else {
                                if _e829_ {
                                    phi_2216_ = true;
                                } else {
                                    phi_2216_ = (_e828_ == 0u);
                                }
                                let _e834_ = phi_2216_;
                                phi_2222_ = bitcast<f32>(select(_e827_, 0u, _e834_));
                            }
                            let _e838_ = phi_2222_;
                            phi_2223_ = _e838_;
                        }
                        let _e840_ = phi_2223_;
                        phi_2224_ = _e840_;
                    }
                    let _e855_ = phi_2224_;
                    if _e157_ {
                        let _e857_ = (_e597_ + _e597_);
                        let _e858_ = (_e598_ + _e598_);
                        phi_2246_ = type_22_(((_e596_ + _e596_) - 1f), -(_e857_), _e857_, (1f - _e858_), (_e857_ * _e193_.x), (_e858_ * _e193_.x));
                    } else {
                        phi_2246_ = type_22_(1f, 0f, 0f, 1f, 0f, 0f);
                    }
                    let _e867_ = phi_2246_;
                    let _e869_ = select(255u, _e111_, (_e111_ < 255u));
                    let _e871_ = (_e869_ < 1536u);
                    if _e871_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e869_] = _e867_.member;
                    let _e874_ = (256u + _e869_);
                    let _e875_ = (_e874_ < 1536u);
                    if _e875_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e874_] = _e867_.member_1_;
                    let _e878_ = (512u + _e869_);
                    let _e879_ = (_e878_ < 1536u);
                    if _e879_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e878_] = _e867_.member_2_;
                    let _e882_ = (768u + _e869_);
                    let _e883_ = (_e882_ < 1536u);
                    if _e883_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e882_] = _e867_.member_3_;
                    let _e886_ = (1024u + _e869_);
                    let _e887_ = (_e886_ < 1536u);
                    if _e887_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e886_] = _e867_.member_4_;
                    let _e890_ = (1280u + _e869_);
                    let _e891_ = (_e890_ < 1536u);
                    if _e891_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e890_] = _e867_.member_5_;
                    workgroupBarrier();
                    phi_2306_ = 1u;
                    loop {
                        let _e894_ = phi_2306_;
                        let _e895_ = (_e894_ < 256u);
                        if _e895_ {
                            let _e897_ = (_e894_ << bitcast<u32>(1i));
                            let _e900_ = (((_e111_ + 1u) * _e897_) - 1u);
                            if (_e900_ < 256u) {
                                let _e902_ = (_e900_ - _e894_);
                                let _e904_ = select(255u, _e902_, (_e902_ < 255u));
                                if (_e904_ < 1536u) {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e907_ = scan_scratch[_e904_];
                                let _e908_ = (256u + _e904_);
                                if (_e908_ < 1536u) {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e911_ = scan_scratch[_e908_];
                                let _e912_ = (512u + _e904_);
                                if (_e912_ < 1536u) {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e915_ = scan_scratch[_e912_];
                                let _e916_ = (768u + _e904_);
                                if (_e916_ < 1536u) {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e919_ = scan_scratch[_e916_];
                                let _e920_ = (1024u + _e904_);
                                if (_e920_ < 1536u) {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e923_ = scan_scratch[_e920_];
                                let _e924_ = (1280u + _e904_);
                                if (_e924_ < 1536u) {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e927_ = scan_scratch[_e924_];
                                let _e929_ = select(255u, _e900_, (_e900_ < 255u));
                                let _e930_ = (_e929_ < 1536u);
                                if _e930_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e932_ = scan_scratch[_e929_];
                                let _e933_ = (256u + _e929_);
                                let _e934_ = (_e933_ < 1536u);
                                if _e934_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e936_ = scan_scratch[_e933_];
                                let _e937_ = (512u + _e929_);
                                let _e938_ = (_e937_ < 1536u);
                                if _e938_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e940_ = scan_scratch[_e937_];
                                let _e941_ = (768u + _e929_);
                                let _e942_ = (_e941_ < 1536u);
                                if _e942_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e944_ = scan_scratch[_e941_];
                                let _e945_ = (1024u + _e929_);
                                let _e946_ = (_e945_ < 1536u);
                                if _e946_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e948_ = scan_scratch[_e945_];
                                let _e949_ = (1280u + _e929_);
                                let _e950_ = (_e949_ < 1536u);
                                if _e950_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                let _e952_ = scan_scratch[_e949_];
                                if _e930_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                scan_scratch[_e929_] = ((_e932_ * _e907_) + (_e936_ * _e915_));
                                if _e934_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                scan_scratch[_e933_] = ((_e932_ * _e911_) + (_e936_ * _e919_));
                                if _e938_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                scan_scratch[_e937_] = ((_e940_ * _e907_) + (_e944_ * _e915_));
                                if _e942_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                scan_scratch[_e941_] = ((_e940_ * _e911_) + (_e944_ * _e919_));
                                if _e946_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                scan_scratch[_e945_] = (((_e932_ * _e923_) + (_e936_ * _e927_)) + _e948_);
                                if _e950_ {
                                } else {
                                    phi_10400_ = true;
                                    break;
                                }
                                scan_scratch[_e949_] = (((_e940_ * _e923_) + (_e944_ * _e927_)) + _e952_);
                            }
                            workgroupBarrier();
                            phi_2307_ = _e897_;
                        } else {
                            phi_2307_ = u32();
                        }
                        let _e974_ = phi_2307_;
                        phi_2306_ = _e974_;
                        phi_10400_ = _e196_;
                        if !(_e895_) {
                            break;
                        }
                    }
                    let _e977_ = phi_10400_;
                    phi_10964_ = _e977_;
                    if _e977_ {
                        break;
                    }
                    let _e978_ = (_e111_ == 255u);
                    if _e978_ {
                        scan_scratch[255] = 1f;
                        scan_scratch[511] = 0f;
                        scan_scratch[767] = 0f;
                        scan_scratch[1023] = 1f;
                        scan_scratch[1279] = 0f;
                        scan_scratch[1535] = 0f;
                    }
                    workgroupBarrier();
                    phi_2569_ = 128u;
                    loop {
                        let _e986_ = phi_2569_;
                        let _e987_ = (_e986_ > 0u);
                        if _e987_ {
                            let _e992_ = (((_e111_ + 1u) * (_e986_ << bitcast<u32>(1i))) - 1u);
                            if (_e992_ < 256u) {
                                let _e994_ = (_e992_ - _e986_);
                                let _e996_ = select(255u, _e994_, (_e994_ < 255u));
                                let _e997_ = (_e996_ < 1536u);
                                if _e997_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e999_ = scan_scratch[_e996_];
                                let _e1000_ = (256u + _e996_);
                                let _e1001_ = (_e1000_ < 1536u);
                                if _e1001_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1003_ = scan_scratch[_e1000_];
                                let _e1004_ = (512u + _e996_);
                                let _e1005_ = (_e1004_ < 1536u);
                                if _e1005_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1007_ = scan_scratch[_e1004_];
                                let _e1008_ = (768u + _e996_);
                                let _e1009_ = (_e1008_ < 1536u);
                                if _e1009_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1011_ = scan_scratch[_e1008_];
                                let _e1012_ = (1024u + _e996_);
                                let _e1013_ = (_e1012_ < 1536u);
                                if _e1013_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1015_ = scan_scratch[_e1012_];
                                let _e1016_ = (1280u + _e996_);
                                let _e1017_ = (_e1016_ < 1536u);
                                if _e1017_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1019_ = scan_scratch[_e1016_];
                                let _e1021_ = select(255u, _e992_, (_e992_ < 255u));
                                let _e1022_ = (_e1021_ < 1536u);
                                if _e1022_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1024_ = scan_scratch[_e1021_];
                                let _e1025_ = (256u + _e1021_);
                                let _e1026_ = (_e1025_ < 1536u);
                                if _e1026_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1028_ = scan_scratch[_e1025_];
                                let _e1029_ = (512u + _e1021_);
                                let _e1030_ = (_e1029_ < 1536u);
                                if _e1030_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1032_ = scan_scratch[_e1029_];
                                let _e1033_ = (768u + _e1021_);
                                let _e1034_ = (_e1033_ < 1536u);
                                if _e1034_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1036_ = scan_scratch[_e1033_];
                                let _e1037_ = (1024u + _e1021_);
                                let _e1038_ = (_e1037_ < 1536u);
                                if _e1038_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1040_ = scan_scratch[_e1037_];
                                let _e1041_ = (1280u + _e1021_);
                                let _e1042_ = (_e1041_ < 1536u);
                                if _e1042_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                let _e1044_ = scan_scratch[_e1041_];
                                if _e997_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e996_] = _e1024_;
                                if _e1001_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1000_] = _e1028_;
                                if _e1005_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1004_] = _e1032_;
                                if _e1009_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1008_] = _e1036_;
                                if _e1013_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1012_] = _e1040_;
                                if _e1017_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1016_] = _e1044_;
                                if _e1022_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1021_] = ((_e999_ * _e1024_) + (_e1003_ * _e1032_));
                                if _e1026_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1025_] = ((_e999_ * _e1028_) + (_e1003_ * _e1036_));
                                if _e1030_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1029_] = ((_e1007_ * _e1024_) + (_e1011_ * _e1032_));
                                if _e1034_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1033_] = ((_e1007_ * _e1028_) + (_e1011_ * _e1036_));
                                if _e1038_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1037_] = (((_e999_ * _e1040_) + (_e1003_ * _e1044_)) + _e1015_);
                                if _e1042_ {
                                } else {
                                    phi_10709_ = true;
                                    break;
                                }
                                scan_scratch[_e1041_] = (((_e1007_ * _e1040_) + (_e1011_ * _e1044_)) + _e1019_);
                            }
                            workgroupBarrier();
                            phi_2570_ = (_e986_ >> bitcast<u32>(1i));
                        } else {
                            phi_2570_ = u32();
                        }
                        let _e1068_ = phi_2570_;
                        phi_2569_ = _e1068_;
                        phi_10709_ = _e977_;
                        if !(_e987_) {
                            break;
                        }
                    }
                    let _e1071_ = phi_10709_;
                    phi_10964_ = _e1071_;
                    if _e1071_ {
                        break;
                    }
                    if _e871_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    if _e875_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    if _e879_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    if _e883_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    if _e887_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e1072_ = scan_scratch[_e886_];
                    if _e891_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e1073_ = scan_scratch[_e890_];
                    workgroupBarrier();
                    if _e157_ {
                        let _e1074_ = (_e193_.x - _e1073_);
                        let _e1077_ = ((_e596_ * _e1072_) + (_e597_ * _e1074_));
                        let _e1081_ = ((_e1073_ + (_e597_ * _e1072_)) + (_e598_ * _e1074_));
                        let _e1092_ = bitcast<u32>(((((_e645_ * _e1081_) + (_e663_ * _e1077_)) + (_e681_ * ((_e193_.x - (_e572_ * _e1077_)) - _e1081_))) + (_e699_ * _e193_.x)));
                        let _e1093_ = (_e1092_ & 2139095040u);
                        if (_e1093_ == 2139095040u) {
                            phi_3112_ = true;
                        } else {
                            phi_3112_ = (_e1093_ == 0u);
                        }
                        let _e1097_ = phi_3112_;
                        let _e1100_ = bitcast<u32>(_e1077_);
                        let _e1101_ = (_e1100_ & 2139095040u);
                        if (_e1101_ == 2139095040u) {
                            phi_3128_ = true;
                        } else {
                            phi_3128_ = (_e1101_ == 0u);
                        }
                        let _e1105_ = phi_3128_;
                        phi_3136_ = type_21_(bitcast<f32>(select(_e1092_, 0u, _e1097_)), bitcast<f32>(select(_e1100_, 0u, _e1105_)));
                    } else {
                        phi_3136_ = type_21_(0f, 0f);
                    }
                    let _e1110_ = phi_3136_;
                    if _e157_ {
                        let _e1114_ = (_e597_ + _e597_);
                        let _e1115_ = (_e598_ + _e598_);
                        phi_3159_ = type_22_(((_e596_ + _e596_) - 1f), -(_e1114_), _e1114_, (1f - _e1115_), (_e1114_ * _e193_.y), (_e1115_ * _e193_.y));
                    } else {
                        phi_3159_ = type_22_(1f, 0f, 0f, 1f, 0f, 0f);
                    }
                    let _e1124_ = phi_3159_;
                    if _e871_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e869_] = _e1124_.member;
                    if _e875_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e874_] = _e1124_.member_1_;
                    if _e879_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e878_] = _e1124_.member_2_;
                    if _e883_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e882_] = _e1124_.member_3_;
                    if _e887_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e886_] = _e1124_.member_4_;
                    if _e891_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e890_] = _e1124_.member_5_;
                    workgroupBarrier();
                    phi_3219_ = 1u;
                    loop {
                        let _e1132_ = phi_3219_;
                        let _e1133_ = (_e1132_ < 256u);
                        if _e1133_ {
                            let _e1135_ = (_e1132_ << bitcast<u32>(1i));
                            let _e1138_ = (((_e111_ + 1u) * _e1135_) - 1u);
                            if (_e1138_ < 256u) {
                                let _e1140_ = (_e1138_ - _e1132_);
                                let _e1142_ = select(255u, _e1140_, (_e1140_ < 255u));
                                if (_e1142_ < 1536u) {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1145_ = scan_scratch[_e1142_];
                                let _e1146_ = (256u + _e1142_);
                                if (_e1146_ < 1536u) {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1149_ = scan_scratch[_e1146_];
                                let _e1150_ = (512u + _e1142_);
                                if (_e1150_ < 1536u) {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1153_ = scan_scratch[_e1150_];
                                let _e1154_ = (768u + _e1142_);
                                if (_e1154_ < 1536u) {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1157_ = scan_scratch[_e1154_];
                                let _e1158_ = (1024u + _e1142_);
                                if (_e1158_ < 1536u) {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1161_ = scan_scratch[_e1158_];
                                let _e1162_ = (1280u + _e1142_);
                                if (_e1162_ < 1536u) {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1165_ = scan_scratch[_e1162_];
                                let _e1167_ = select(255u, _e1138_, (_e1138_ < 255u));
                                let _e1168_ = (_e1167_ < 1536u);
                                if _e1168_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1170_ = scan_scratch[_e1167_];
                                let _e1171_ = (256u + _e1167_);
                                let _e1172_ = (_e1171_ < 1536u);
                                if _e1172_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1174_ = scan_scratch[_e1171_];
                                let _e1175_ = (512u + _e1167_);
                                let _e1176_ = (_e1175_ < 1536u);
                                if _e1176_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1178_ = scan_scratch[_e1175_];
                                let _e1179_ = (768u + _e1167_);
                                let _e1180_ = (_e1179_ < 1536u);
                                if _e1180_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1182_ = scan_scratch[_e1179_];
                                let _e1183_ = (1024u + _e1167_);
                                let _e1184_ = (_e1183_ < 1536u);
                                if _e1184_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1186_ = scan_scratch[_e1183_];
                                let _e1187_ = (1280u + _e1167_);
                                let _e1188_ = (_e1187_ < 1536u);
                                if _e1188_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                let _e1190_ = scan_scratch[_e1187_];
                                if _e1168_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                scan_scratch[_e1167_] = ((_e1170_ * _e1145_) + (_e1174_ * _e1153_));
                                if _e1172_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                scan_scratch[_e1171_] = ((_e1170_ * _e1149_) + (_e1174_ * _e1157_));
                                if _e1176_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                scan_scratch[_e1175_] = ((_e1178_ * _e1145_) + (_e1182_ * _e1153_));
                                if _e1180_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                scan_scratch[_e1179_] = ((_e1178_ * _e1149_) + (_e1182_ * _e1157_));
                                if _e1184_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                scan_scratch[_e1183_] = (((_e1170_ * _e1161_) + (_e1174_ * _e1165_)) + _e1186_);
                                if _e1188_ {
                                } else {
                                    phi_10724_ = true;
                                    break;
                                }
                                scan_scratch[_e1187_] = (((_e1178_ * _e1161_) + (_e1182_ * _e1165_)) + _e1190_);
                            }
                            workgroupBarrier();
                            phi_3220_ = _e1135_;
                        } else {
                            phi_3220_ = u32();
                        }
                        let _e1212_ = phi_3220_;
                        phi_3219_ = _e1212_;
                        phi_10724_ = _e1071_;
                        if !(_e1133_) {
                            break;
                        }
                    }
                    let _e1215_ = phi_10724_;
                    phi_10964_ = _e1215_;
                    if _e1215_ {
                        break;
                    }
                    if _e978_ {
                        scan_scratch[255] = 1f;
                        scan_scratch[511] = 0f;
                        scan_scratch[767] = 0f;
                        scan_scratch[1023] = 1f;
                        scan_scratch[1279] = 0f;
                        scan_scratch[1535] = 0f;
                    }
                    workgroupBarrier();
                    phi_3482_ = 128u;
                    loop {
                        let _e1223_ = phi_3482_;
                        let _e1224_ = (_e1223_ > 0u);
                        if _e1224_ {
                            let _e1229_ = (((_e111_ + 1u) * (_e1223_ << bitcast<u32>(1i))) - 1u);
                            if (_e1229_ < 256u) {
                                let _e1231_ = (_e1229_ - _e1223_);
                                let _e1233_ = select(255u, _e1231_, (_e1231_ < 255u));
                                let _e1234_ = (_e1233_ < 1536u);
                                if _e1234_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1236_ = scan_scratch[_e1233_];
                                let _e1237_ = (256u + _e1233_);
                                let _e1238_ = (_e1237_ < 1536u);
                                if _e1238_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1240_ = scan_scratch[_e1237_];
                                let _e1241_ = (512u + _e1233_);
                                let _e1242_ = (_e1241_ < 1536u);
                                if _e1242_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1244_ = scan_scratch[_e1241_];
                                let _e1245_ = (768u + _e1233_);
                                let _e1246_ = (_e1245_ < 1536u);
                                if _e1246_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1248_ = scan_scratch[_e1245_];
                                let _e1249_ = (1024u + _e1233_);
                                let _e1250_ = (_e1249_ < 1536u);
                                if _e1250_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1252_ = scan_scratch[_e1249_];
                                let _e1253_ = (1280u + _e1233_);
                                let _e1254_ = (_e1253_ < 1536u);
                                if _e1254_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1256_ = scan_scratch[_e1253_];
                                let _e1258_ = select(255u, _e1229_, (_e1229_ < 255u));
                                let _e1259_ = (_e1258_ < 1536u);
                                if _e1259_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1261_ = scan_scratch[_e1258_];
                                let _e1262_ = (256u + _e1258_);
                                let _e1263_ = (_e1262_ < 1536u);
                                if _e1263_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1265_ = scan_scratch[_e1262_];
                                let _e1266_ = (512u + _e1258_);
                                let _e1267_ = (_e1266_ < 1536u);
                                if _e1267_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1269_ = scan_scratch[_e1266_];
                                let _e1270_ = (768u + _e1258_);
                                let _e1271_ = (_e1270_ < 1536u);
                                if _e1271_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1273_ = scan_scratch[_e1270_];
                                let _e1274_ = (1024u + _e1258_);
                                let _e1275_ = (_e1274_ < 1536u);
                                if _e1275_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1277_ = scan_scratch[_e1274_];
                                let _e1278_ = (1280u + _e1258_);
                                let _e1279_ = (_e1278_ < 1536u);
                                if _e1279_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                let _e1281_ = scan_scratch[_e1278_];
                                if _e1234_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1233_] = _e1261_;
                                if _e1238_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1237_] = _e1265_;
                                if _e1242_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1241_] = _e1269_;
                                if _e1246_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1245_] = _e1273_;
                                if _e1250_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1249_] = _e1277_;
                                if _e1254_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1253_] = _e1281_;
                                if _e1259_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1258_] = ((_e1236_ * _e1261_) + (_e1240_ * _e1269_));
                                if _e1263_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1262_] = ((_e1236_ * _e1265_) + (_e1240_ * _e1273_));
                                if _e1267_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1266_] = ((_e1244_ * _e1261_) + (_e1248_ * _e1269_));
                                if _e1271_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1270_] = ((_e1244_ * _e1265_) + (_e1248_ * _e1273_));
                                if _e1275_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1274_] = (((_e1236_ * _e1277_) + (_e1240_ * _e1281_)) + _e1252_);
                                if _e1279_ {
                                } else {
                                    phi_10744_ = true;
                                    break;
                                }
                                scan_scratch[_e1278_] = (((_e1244_ * _e1277_) + (_e1248_ * _e1281_)) + _e1256_);
                            }
                            workgroupBarrier();
                            phi_3483_ = (_e1223_ >> bitcast<u32>(1i));
                        } else {
                            phi_3483_ = u32();
                        }
                        let _e1305_ = phi_3483_;
                        phi_3482_ = _e1305_;
                        phi_10744_ = _e1215_;
                        if !(_e1224_) {
                            break;
                        }
                    }
                    let _e1308_ = phi_10744_;
                    phi_10964_ = _e1308_;
                    if _e1308_ {
                        break;
                    }
                    if _e871_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    if _e875_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    if _e879_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    if _e883_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    if _e887_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e1309_ = scan_scratch[_e886_];
                    if _e891_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    let _e1310_ = scan_scratch[_e890_];
                    workgroupBarrier();
                    if _e157_ {
                        let _e1311_ = (_e193_.y - _e1310_);
                        let _e1314_ = ((_e596_ * _e1309_) + (_e597_ * _e1311_));
                        let _e1318_ = ((_e1310_ + (_e597_ * _e1309_)) + (_e598_ * _e1311_));
                        let _e1329_ = bitcast<u32>(((((_e645_ * _e1318_) + (_e663_ * _e1314_)) + (_e681_ * ((_e193_.y - (_e572_ * _e1314_)) - _e1318_))) + (_e699_ * _e193_.y)));
                        let _e1330_ = (_e1329_ & 2139095040u);
                        if (_e1330_ == 2139095040u) {
                            phi_4025_ = true;
                        } else {
                            phi_4025_ = (_e1330_ == 0u);
                        }
                        let _e1334_ = phi_4025_;
                        let _e1337_ = bitcast<u32>(_e1314_);
                        let _e1338_ = (_e1337_ & 2139095040u);
                        if (_e1338_ == 2139095040u) {
                            phi_4041_ = true;
                        } else {
                            phi_4041_ = (_e1338_ == 0u);
                        }
                        let _e1342_ = phi_4041_;
                        phi_4049_ = type_21_(bitcast<f32>(select(_e1329_, 0u, _e1334_)), bitcast<f32>(select(_e1337_, 0u, _e1342_)));
                    } else {
                        phi_4049_ = type_21_(0f, 0f);
                    }
                    let _e1347_ = phi_4049_;
                    if _e871_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e869_] = _e1110_.member;
                    if _e875_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e874_] = _e1347_.member;
                    if _e879_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e878_] = _e1110_.member_1_;
                    if _e883_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e882_] = _e1347_.member_1_;
                    if _e887_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e886_] = 0f;
                    if _e891_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e890_] = 0f;
                    workgroupBarrier();
                    if (_e111_ == 0u) {
                        phi_4114_ = type_15_(0u, select(_e153_, 256u, (256u < _e153_)));
                        phi_4117_ = type_23_(array<f32, 4>(0f, 0f, 0f, 0f));
                        phi_4119_ = type_23_(array<f32, 4>(0f, 0f, 0f, 0f));
                        loop {
                            let _e1353_ = phi_4114_;
                            let _e1355_ = phi_4117_;
                            let _e1357_ = phi_4119_;
                            if (_e1353_.member < _e1353_.member_1_) {
                                phi_4115_ = type_15_((_e1353_.member + 1u), _e1353_.member_1_);
                                phi_4142_ = type_15_(1u, _e1353_.member);
                            } else {
                                phi_4115_ = _e1353_;
                                phi_4142_ = type_15_(0u, u32());
                            }
                            let _e1370_ = phi_4115_;
                            let _e1372_ = phi_4142_;
                            let _e1376_ = (bitcast<i32>(_e1372_.member) != 0i);
                            if _e1376_ {
                                if (_e1372_.member_1_ < 1536u) {
                                } else {
                                    phi_10759_ = true;
                                    break;
                                }
                                let _e1379_ = scan_scratch[_e1372_.member_1_];
                                let _e1380_ = (256u + _e1372_.member_1_);
                                if (_e1380_ < 1536u) {
                                } else {
                                    phi_10759_ = true;
                                    break;
                                }
                                let _e1383_ = scan_scratch[_e1380_];
                                let _e1384_ = (512u + _e1372_.member_1_);
                                if (_e1384_ < 1536u) {
                                } else {
                                    phi_10759_ = true;
                                    break;
                                }
                                let _e1387_ = scan_scratch[_e1384_];
                                let _e1388_ = (768u + _e1372_.member_1_);
                                if (_e1388_ < 1536u) {
                                } else {
                                    phi_10759_ = true;
                                    break;
                                }
                                let _e1391_ = scan_scratch[_e1388_];
                                let _e1392_ = (_e738_ * _e1379_);
                                let _e1393_ = (_e738_ * _e1383_);
                                let _e1396_ = bitcast<u32>((_e627_ * _e1387_));
                                let _e1397_ = (_e1396_ & 2139095040u);
                                let _e1398_ = (_e1397_ == 2139095040u);
                                if _e1398_ {
                                    phi_4195_ = true;
                                } else {
                                    phi_4195_ = (_e1397_ == 0u);
                                }
                                let _e1401_ = phi_4195_;
                                if _e1398_ {
                                    phi_4211_ = true;
                                } else {
                                    phi_4211_ = (_e1397_ == 0u);
                                }
                                let _e1406_ = phi_4211_;
                                if _e1398_ {
                                    phi_4227_ = true;
                                } else {
                                    phi_4227_ = (_e1397_ == 0u);
                                }
                                let _e1411_ = phi_4227_;
                                if _e1398_ {
                                    phi_4243_ = true;
                                } else {
                                    phi_4243_ = (_e1397_ == 0u);
                                }
                                let _e1416_ = phi_4243_;
                                let _e1421_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1396_, 0u, _e1401_))) & 2147483647u));
                                let _e1424_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1396_, 0u, _e1406_))) & 2147483647u));
                                let _e1427_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1396_, 0u, _e1411_))) & 2147483647u));
                                let _e1430_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1396_, 0u, _e1416_))) & 2147483647u));
                                if (_e1421_ != _e1421_) {
                                    phi_7860_ = true;
                                } else {
                                    phi_7860_ = (1000000000000000000f <= _e1421_);
                                }
                                let _e1434_ = phi_7860_;
                                if (_e1424_ != _e1424_) {
                                    phi_7875_ = true;
                                } else {
                                    phi_7875_ = (1000000000000000000f <= _e1424_);
                                }
                                let _e1439_ = phi_7875_;
                                if (_e1427_ != _e1427_) {
                                    phi_7890_ = true;
                                } else {
                                    phi_7890_ = (1000000000000000000f <= _e1427_);
                                }
                                let _e1444_ = phi_7890_;
                                if (_e1430_ != _e1430_) {
                                    phi_7905_ = true;
                                } else {
                                    phi_7905_ = (1000000000000000000f <= _e1430_);
                                }
                                let _e1449_ = phi_7905_;
                                let _e1455_ = (_e555_ <= 0f);
                                let _e1456_ = select((_e555_ * select(_e1421_, 1000000000000000000f, _e1434_)), 0f, _e1455_);
                                let _e1457_ = select((_e555_ * select(_e1424_, 1000000000000000000f, _e1439_)), 0f, _e1455_);
                                let _e1458_ = select((_e555_ * select(_e1427_, 1000000000000000000f, _e1444_)), 0f, _e1455_);
                                let _e1459_ = select((_e555_ * select(_e1430_, 1000000000000000000f, _e1449_)), 0f, _e1455_);
                                let _e1460_ = (1f + _e1456_);
                                let _e1461_ = (1f + _e1457_);
                                let _e1462_ = (1f + _e1458_);
                                let _e1463_ = (1f + _e1459_);
                                let _e1466_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1460_)));
                                let _e1469_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1461_)));
                                let _e1472_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1462_)));
                                let _e1475_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1463_)));
                                let _e1485_ = (_e1466_ + (_e1466_ * (1f - (_e1460_ * _e1466_))));
                                let _e1487_ = (_e1469_ + (_e1469_ * (1f - (_e1461_ * _e1469_))));
                                let _e1489_ = (_e1472_ + (_e1472_ * (1f - (_e1462_ * _e1472_))));
                                let _e1491_ = (_e1475_ + (_e1475_ * (1f - (_e1463_ * _e1475_))));
                                let _e1517_ = (1f - (_e543_ * select((_e1485_ + (_e1485_ * (1f - (_e1460_ * _e1485_)))), 1f, (_e1456_ <= 0f))));
                                let _e1519_ = (1f - (_e543_ * select((_e1487_ + (_e1487_ * (1f - (_e1461_ * _e1487_)))), 1f, (_e1457_ <= 0f))));
                                let _e1521_ = (1f - (_e543_ * select((_e1489_ + (_e1489_ * (1f - (_e1462_ * _e1489_)))), 1f, (_e1458_ <= 0f))));
                                let _e1523_ = (1f - (_e543_ * select((_e1491_ + (_e1491_ * (1f - (_e1463_ * _e1491_)))), 1f, (_e1459_ <= 0f))));
                                if (_e1517_ != _e1517_) {
                                    phi_7920_ = true;
                                } else {
                                    phi_7920_ = (0f >= _e1517_);
                                }
                                let _e1527_ = phi_7920_;
                                let _e1528_ = select(_e1517_, 0f, _e1527_);
                                if (_e1519_ != _e1519_) {
                                    phi_7935_ = true;
                                } else {
                                    phi_7935_ = (0f >= _e1519_);
                                }
                                let _e1532_ = phi_7935_;
                                let _e1533_ = select(_e1519_, 0f, _e1532_);
                                if (_e1521_ != _e1521_) {
                                    phi_7950_ = true;
                                } else {
                                    phi_7950_ = (0f >= _e1521_);
                                }
                                let _e1537_ = phi_7950_;
                                let _e1538_ = select(_e1521_, 0f, _e1537_);
                                if (_e1523_ != _e1523_) {
                                    phi_7965_ = true;
                                } else {
                                    phi_7965_ = (0f >= _e1523_);
                                }
                                let _e1542_ = phi_7965_;
                                let _e1543_ = select(_e1523_, 0f, _e1542_);
                                if (_e1528_ != _e1528_) {
                                    phi_7980_ = true;
                                } else {
                                    phi_7980_ = (1f <= _e1528_);
                                }
                                let _e1547_ = phi_7980_;
                                let _e1548_ = select(_e1528_, 1f, _e1547_);
                                if (_e1533_ != _e1533_) {
                                    phi_7995_ = true;
                                } else {
                                    phi_7995_ = (1f <= _e1533_);
                                }
                                let _e1552_ = phi_7995_;
                                let _e1553_ = select(_e1533_, 1f, _e1552_);
                                if (_e1538_ != _e1538_) {
                                    phi_8010_ = true;
                                } else {
                                    phi_8010_ = (1f <= _e1538_);
                                }
                                let _e1557_ = phi_8010_;
                                let _e1558_ = select(_e1538_, 1f, _e1557_);
                                if (_e1543_ != _e1543_) {
                                    phi_8025_ = true;
                                } else {
                                    phi_8025_ = (1f <= _e1543_);
                                }
                                let _e1562_ = phi_8025_;
                                let _e1563_ = select(_e1543_, 1f, _e1562_);
                                let _e1566_ = (_e537_ * _e1357_.member[0]);
                                let _e1569_ = (_e537_ * _e1357_.member[1]);
                                let _e1572_ = (_e537_ * _e1357_.member[2]);
                                let _e1575_ = (_e537_ * _e1357_.member[3]);
                                let _e1576_ = (1f - _e561_);
                                let _e1577_ = (select(select(select(0f, 1f, (1f <= _e477_)), _e477_, (_e477_ <= 1f)), 0f, (_e477_ <= 0f)) * _e1576_);
                                let _e1579_ = (_e1392_ - (_e1577_ * _e1566_));
                                let _e1581_ = (_e1392_ - (_e1577_ * _e1569_));
                                let _e1583_ = (_e1392_ - (_e1577_ * _e1572_));
                                let _e1585_ = (_e1392_ - (_e1577_ * _e1575_));
                                if (_e1579_ != _e1579_) {
                                    phi_8040_ = true;
                                } else {
                                    phi_8040_ = (-1f >= _e1579_);
                                }
                                let _e1589_ = phi_8040_;
                                let _e1590_ = select(_e1579_, -1f, _e1589_);
                                if (_e1581_ != _e1581_) {
                                    phi_8055_ = true;
                                } else {
                                    phi_8055_ = (-1f >= _e1581_);
                                }
                                let _e1594_ = phi_8055_;
                                let _e1595_ = select(_e1581_, -1f, _e1594_);
                                if (_e1583_ != _e1583_) {
                                    phi_8070_ = true;
                                } else {
                                    phi_8070_ = (-1f >= _e1583_);
                                }
                                let _e1599_ = phi_8070_;
                                let _e1600_ = select(_e1583_, -1f, _e1599_);
                                if (_e1585_ != _e1585_) {
                                    phi_8085_ = true;
                                } else {
                                    phi_8085_ = (-1f >= _e1585_);
                                }
                                let _e1604_ = phi_8085_;
                                let _e1605_ = select(_e1585_, -1f, _e1604_);
                                if (_e1590_ != _e1590_) {
                                    phi_8100_ = true;
                                } else {
                                    phi_8100_ = (1f <= _e1590_);
                                }
                                let _e1609_ = phi_8100_;
                                let _e1610_ = select(_e1590_, 1f, _e1609_);
                                if (_e1595_ != _e1595_) {
                                    phi_8115_ = true;
                                } else {
                                    phi_8115_ = (1f <= _e1595_);
                                }
                                let _e1614_ = phi_8115_;
                                let _e1615_ = select(_e1595_, 1f, _e1614_);
                                if (_e1600_ != _e1600_) {
                                    phi_8130_ = true;
                                } else {
                                    phi_8130_ = (1f <= _e1600_);
                                }
                                let _e1619_ = phi_8130_;
                                let _e1620_ = select(_e1600_, 1f, _e1619_);
                                if (_e1605_ != _e1605_) {
                                    phi_8145_ = true;
                                } else {
                                    phi_8145_ = (1f <= _e1605_);
                                }
                                let _e1624_ = phi_8145_;
                                let _e1625_ = select(_e1605_, 1f, _e1624_);
                                let _e1655_ = select(0f, _e1579_, (bitcast<f32>((bitcast<u32>(_e1579_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1657_ = select(0f, _e1581_, (bitcast<f32>((bitcast<u32>(_e1581_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1659_ = select(0f, _e1583_, (bitcast<f32>((bitcast<u32>(_e1583_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1661_ = select(0f, _e1585_, (bitcast<f32>((bitcast<u32>(_e1585_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1662_ = (_e1655_ * 499.99997f);
                                let _e1663_ = (_e1657_ * 499.99997f);
                                let _e1664_ = (_e1659_ * 499.99997f);
                                let _e1665_ = (_e1661_ * 499.99997f);
                                if (_e1662_ != _e1662_) {
                                    phi_8160_ = true;
                                } else {
                                    phi_8160_ = (0f >= _e1662_);
                                }
                                let _e1669_ = phi_8160_;
                                let _e1670_ = select(_e1662_, 0f, _e1669_);
                                if (_e1663_ != _e1663_) {
                                    phi_8175_ = true;
                                } else {
                                    phi_8175_ = (0f >= _e1663_);
                                }
                                let _e1674_ = phi_8175_;
                                let _e1675_ = select(_e1663_, 0f, _e1674_);
                                if (_e1664_ != _e1664_) {
                                    phi_8190_ = true;
                                } else {
                                    phi_8190_ = (0f >= _e1664_);
                                }
                                let _e1679_ = phi_8190_;
                                let _e1680_ = select(_e1664_, 0f, _e1679_);
                                if (_e1665_ != _e1665_) {
                                    phi_8205_ = true;
                                } else {
                                    phi_8205_ = (0f >= _e1665_);
                                }
                                let _e1684_ = phi_8205_;
                                let _e1685_ = select(_e1665_, 0f, _e1684_);
                                if (_e1670_ != _e1670_) {
                                    phi_8220_ = true;
                                } else {
                                    phi_8220_ = (1f <= _e1670_);
                                }
                                let _e1689_ = phi_8220_;
                                let _e1690_ = select(_e1670_, 1f, _e1689_);
                                if (_e1675_ != _e1675_) {
                                    phi_8235_ = true;
                                } else {
                                    phi_8235_ = (1f <= _e1675_);
                                }
                                let _e1694_ = phi_8235_;
                                let _e1695_ = select(_e1675_, 1f, _e1694_);
                                if (_e1680_ != _e1680_) {
                                    phi_8250_ = true;
                                } else {
                                    phi_8250_ = (1f <= _e1680_);
                                }
                                let _e1699_ = phi_8250_;
                                let _e1700_ = select(_e1680_, 1f, _e1699_);
                                if (_e1685_ != _e1685_) {
                                    phi_8265_ = true;
                                } else {
                                    phi_8265_ = (1f <= _e1685_);
                                }
                                let _e1704_ = phi_8265_;
                                let _e1705_ = select(_e1685_, 1f, _e1704_);
                                let _e1726_ = (_e1655_ - 0.002f);
                                let _e1727_ = (_e1657_ - 0.002f);
                                let _e1728_ = (_e1659_ - 0.002f);
                                let _e1729_ = (_e1661_ - 0.002f);
                                if (_e1726_ != _e1726_) {
                                    phi_8280_ = true;
                                } else {
                                    phi_8280_ = (0f >= _e1726_);
                                }
                                let _e1733_ = phi_8280_;
                                if (_e1727_ != _e1727_) {
                                    phi_8295_ = true;
                                } else {
                                    phi_8295_ = (0f >= _e1727_);
                                }
                                let _e1738_ = phi_8295_;
                                if (_e1728_ != _e1728_) {
                                    phi_8310_ = true;
                                } else {
                                    phi_8310_ = (0f >= _e1728_);
                                }
                                let _e1743_ = phi_8310_;
                                if (_e1729_ != _e1729_) {
                                    phi_8325_ = true;
                                } else {
                                    phi_8325_ = (0f >= _e1729_);
                                }
                                let _e1748_ = phi_8325_;
                                let _e1750_ = ((0.001f * (((_e1690_ * _e1690_) * _e1690_) * (2f - _e1690_))) + select(_e1726_, 0f, _e1733_));
                                let _e1751_ = ((0.001f * (((_e1695_ * _e1695_) * _e1695_) * (2f - _e1695_))) + select(_e1727_, 0f, _e1738_));
                                let _e1752_ = ((0.001f * (((_e1700_ * _e1700_) * _e1700_) * (2f - _e1700_))) + select(_e1728_, 0f, _e1743_));
                                let _e1753_ = ((0.001f * (((_e1705_ * _e1705_) * _e1705_) * (2f - _e1705_))) + select(_e1729_, 0f, _e1748_));
                                let _e1766_ = (_e561_ <= 0f);
                                let _e1791_ = bitcast<u32>((((1f - (_e561_ * _e1548_)) * _e1566_) + (_e1548_ * select(((_e1576_ * _e1750_) + (_e561_ * (_e1610_ * (1f - (0.33333334f * (_e1610_ * _e1610_)))))), _e1750_, _e1766_))));
                                let _e1792_ = (_e1791_ & 2139095040u);
                                if (_e1792_ == 2139095040u) {
                                    phi_4650_ = true;
                                } else {
                                    phi_4650_ = (_e1792_ == 0u);
                                }
                                let _e1796_ = phi_4650_;
                                let _e1798_ = bitcast<f32>(select(_e1791_, 0u, _e1796_));
                                let _e1799_ = bitcast<u32>((((1f - (_e561_ * _e1553_)) * _e1569_) + (_e1553_ * select(((_e1576_ * _e1751_) + (_e561_ * (_e1615_ * (1f - (0.33333334f * (_e1615_ * _e1615_)))))), _e1751_, _e1766_))));
                                let _e1800_ = (_e1799_ & 2139095040u);
                                if (_e1800_ == 2139095040u) {
                                    phi_4666_ = true;
                                } else {
                                    phi_4666_ = (_e1800_ == 0u);
                                }
                                let _e1804_ = phi_4666_;
                                let _e1807_ = bitcast<u32>((((1f - (_e561_ * _e1558_)) * _e1572_) + (_e1558_ * select(((_e1576_ * _e1752_) + (_e561_ * (_e1620_ * (1f - (0.33333334f * (_e1620_ * _e1620_)))))), _e1752_, _e1766_))));
                                let _e1808_ = (_e1807_ & 2139095040u);
                                if (_e1808_ == 2139095040u) {
                                    phi_4682_ = true;
                                } else {
                                    phi_4682_ = (_e1808_ == 0u);
                                }
                                let _e1812_ = phi_4682_;
                                let _e1815_ = bitcast<u32>((((1f - (_e561_ * _e1563_)) * _e1575_) + (_e1563_ * select(((_e1576_ * _e1753_) + (_e561_ * (_e1625_ * (1f - (0.33333334f * (_e1625_ * _e1625_)))))), _e1753_, _e1766_))));
                                let _e1816_ = (_e1815_ & 2139095040u);
                                if (_e1816_ == 2139095040u) {
                                    phi_4698_ = true;
                                } else {
                                    phi_4698_ = (_e1816_ == 0u);
                                }
                                let _e1820_ = phi_4698_;
                                let _e1825_ = bitcast<u32>((_e627_ * _e1391_));
                                let _e1826_ = (_e1825_ & 2139095040u);
                                let _e1827_ = (_e1826_ == 2139095040u);
                                if _e1827_ {
                                    phi_4720_ = true;
                                } else {
                                    phi_4720_ = (_e1826_ == 0u);
                                }
                                let _e1830_ = phi_4720_;
                                if _e1827_ {
                                    phi_4736_ = true;
                                } else {
                                    phi_4736_ = (_e1826_ == 0u);
                                }
                                let _e1835_ = phi_4736_;
                                if _e1827_ {
                                    phi_4752_ = true;
                                } else {
                                    phi_4752_ = (_e1826_ == 0u);
                                }
                                let _e1840_ = phi_4752_;
                                if _e1827_ {
                                    phi_4768_ = true;
                                } else {
                                    phi_4768_ = (_e1826_ == 0u);
                                }
                                let _e1845_ = phi_4768_;
                                let _e1850_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1825_, 0u, _e1830_))) & 2147483647u));
                                let _e1853_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1825_, 0u, _e1835_))) & 2147483647u));
                                let _e1856_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1825_, 0u, _e1840_))) & 2147483647u));
                                let _e1859_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1825_, 0u, _e1845_))) & 2147483647u));
                                if (_e1850_ != _e1850_) {
                                    phi_8340_ = true;
                                } else {
                                    phi_8340_ = (1000000000000000000f <= _e1850_);
                                }
                                let _e1863_ = phi_8340_;
                                if (_e1853_ != _e1853_) {
                                    phi_8355_ = true;
                                } else {
                                    phi_8355_ = (1000000000000000000f <= _e1853_);
                                }
                                let _e1868_ = phi_8355_;
                                if (_e1856_ != _e1856_) {
                                    phi_8370_ = true;
                                } else {
                                    phi_8370_ = (1000000000000000000f <= _e1856_);
                                }
                                let _e1873_ = phi_8370_;
                                if (_e1859_ != _e1859_) {
                                    phi_8385_ = true;
                                } else {
                                    phi_8385_ = (1000000000000000000f <= _e1859_);
                                }
                                let _e1878_ = phi_8385_;
                                let _e1884_ = select((_e555_ * select(_e1850_, 1000000000000000000f, _e1863_)), 0f, _e1455_);
                                let _e1885_ = select((_e555_ * select(_e1853_, 1000000000000000000f, _e1868_)), 0f, _e1455_);
                                let _e1886_ = select((_e555_ * select(_e1856_, 1000000000000000000f, _e1873_)), 0f, _e1455_);
                                let _e1887_ = select((_e555_ * select(_e1859_, 1000000000000000000f, _e1878_)), 0f, _e1455_);
                                let _e1888_ = (1f + _e1884_);
                                let _e1889_ = (1f + _e1885_);
                                let _e1890_ = (1f + _e1886_);
                                let _e1891_ = (1f + _e1887_);
                                let _e1894_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1888_)));
                                let _e1897_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1889_)));
                                let _e1900_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1890_)));
                                let _e1903_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1891_)));
                                let _e1913_ = (_e1894_ + (_e1894_ * (1f - (_e1888_ * _e1894_))));
                                let _e1915_ = (_e1897_ + (_e1897_ * (1f - (_e1889_ * _e1897_))));
                                let _e1917_ = (_e1900_ + (_e1900_ * (1f - (_e1890_ * _e1900_))));
                                let _e1919_ = (_e1903_ + (_e1903_ * (1f - (_e1891_ * _e1903_))));
                                let _e1945_ = (1f - (_e543_ * select((_e1913_ + (_e1913_ * (1f - (_e1888_ * _e1913_)))), 1f, (_e1884_ <= 0f))));
                                let _e1947_ = (1f - (_e543_ * select((_e1915_ + (_e1915_ * (1f - (_e1889_ * _e1915_)))), 1f, (_e1885_ <= 0f))));
                                let _e1949_ = (1f - (_e543_ * select((_e1917_ + (_e1917_ * (1f - (_e1890_ * _e1917_)))), 1f, (_e1886_ <= 0f))));
                                let _e1951_ = (1f - (_e543_ * select((_e1919_ + (_e1919_ * (1f - (_e1891_ * _e1919_)))), 1f, (_e1887_ <= 0f))));
                                if (_e1945_ != _e1945_) {
                                    phi_8400_ = true;
                                } else {
                                    phi_8400_ = (0f >= _e1945_);
                                }
                                let _e1955_ = phi_8400_;
                                let _e1956_ = select(_e1945_, 0f, _e1955_);
                                if (_e1947_ != _e1947_) {
                                    phi_8415_ = true;
                                } else {
                                    phi_8415_ = (0f >= _e1947_);
                                }
                                let _e1960_ = phi_8415_;
                                let _e1961_ = select(_e1947_, 0f, _e1960_);
                                if (_e1949_ != _e1949_) {
                                    phi_8430_ = true;
                                } else {
                                    phi_8430_ = (0f >= _e1949_);
                                }
                                let _e1965_ = phi_8430_;
                                let _e1966_ = select(_e1949_, 0f, _e1965_);
                                if (_e1951_ != _e1951_) {
                                    phi_8445_ = true;
                                } else {
                                    phi_8445_ = (0f >= _e1951_);
                                }
                                let _e1970_ = phi_8445_;
                                let _e1971_ = select(_e1951_, 0f, _e1970_);
                                if (_e1956_ != _e1956_) {
                                    phi_8460_ = true;
                                } else {
                                    phi_8460_ = (1f <= _e1956_);
                                }
                                let _e1975_ = phi_8460_;
                                let _e1976_ = select(_e1956_, 1f, _e1975_);
                                if (_e1961_ != _e1961_) {
                                    phi_8475_ = true;
                                } else {
                                    phi_8475_ = (1f <= _e1961_);
                                }
                                let _e1980_ = phi_8475_;
                                let _e1981_ = select(_e1961_, 1f, _e1980_);
                                if (_e1966_ != _e1966_) {
                                    phi_8490_ = true;
                                } else {
                                    phi_8490_ = (1f <= _e1966_);
                                }
                                let _e1985_ = phi_8490_;
                                let _e1986_ = select(_e1966_, 1f, _e1985_);
                                if (_e1971_ != _e1971_) {
                                    phi_8505_ = true;
                                } else {
                                    phi_8505_ = (1f <= _e1971_);
                                }
                                let _e1990_ = phi_8505_;
                                let _e1991_ = select(_e1971_, 1f, _e1990_);
                                let _e1994_ = (_e537_ * _e1355_.member[0]);
                                let _e1997_ = (_e537_ * _e1355_.member[1]);
                                let _e2000_ = (_e537_ * _e1355_.member[2]);
                                let _e2003_ = (_e537_ * _e1355_.member[3]);
                                let _e2005_ = (_e1393_ - (_e1577_ * _e1994_));
                                let _e2007_ = (_e1393_ - (_e1577_ * _e1997_));
                                let _e2009_ = (_e1393_ - (_e1577_ * _e2000_));
                                let _e2011_ = (_e1393_ - (_e1577_ * _e2003_));
                                if (_e2005_ != _e2005_) {
                                    phi_8520_ = true;
                                } else {
                                    phi_8520_ = (-1f >= _e2005_);
                                }
                                let _e2015_ = phi_8520_;
                                let _e2016_ = select(_e2005_, -1f, _e2015_);
                                if (_e2007_ != _e2007_) {
                                    phi_8535_ = true;
                                } else {
                                    phi_8535_ = (-1f >= _e2007_);
                                }
                                let _e2020_ = phi_8535_;
                                let _e2021_ = select(_e2007_, -1f, _e2020_);
                                if (_e2009_ != _e2009_) {
                                    phi_8550_ = true;
                                } else {
                                    phi_8550_ = (-1f >= _e2009_);
                                }
                                let _e2025_ = phi_8550_;
                                let _e2026_ = select(_e2009_, -1f, _e2025_);
                                if (_e2011_ != _e2011_) {
                                    phi_8565_ = true;
                                } else {
                                    phi_8565_ = (-1f >= _e2011_);
                                }
                                let _e2030_ = phi_8565_;
                                let _e2031_ = select(_e2011_, -1f, _e2030_);
                                if (_e2016_ != _e2016_) {
                                    phi_8580_ = true;
                                } else {
                                    phi_8580_ = (1f <= _e2016_);
                                }
                                let _e2035_ = phi_8580_;
                                let _e2036_ = select(_e2016_, 1f, _e2035_);
                                if (_e2021_ != _e2021_) {
                                    phi_8595_ = true;
                                } else {
                                    phi_8595_ = (1f <= _e2021_);
                                }
                                let _e2040_ = phi_8595_;
                                let _e2041_ = select(_e2021_, 1f, _e2040_);
                                if (_e2026_ != _e2026_) {
                                    phi_8610_ = true;
                                } else {
                                    phi_8610_ = (1f <= _e2026_);
                                }
                                let _e2045_ = phi_8610_;
                                let _e2046_ = select(_e2026_, 1f, _e2045_);
                                if (_e2031_ != _e2031_) {
                                    phi_8625_ = true;
                                } else {
                                    phi_8625_ = (1f <= _e2031_);
                                }
                                let _e2050_ = phi_8625_;
                                let _e2051_ = select(_e2031_, 1f, _e2050_);
                                let _e2081_ = select(0f, _e2005_, (bitcast<f32>((bitcast<u32>(_e2005_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e2083_ = select(0f, _e2007_, (bitcast<f32>((bitcast<u32>(_e2007_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e2085_ = select(0f, _e2009_, (bitcast<f32>((bitcast<u32>(_e2009_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e2087_ = select(0f, _e2011_, (bitcast<f32>((bitcast<u32>(_e2011_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e2088_ = (_e2081_ * 499.99997f);
                                let _e2089_ = (_e2083_ * 499.99997f);
                                let _e2090_ = (_e2085_ * 499.99997f);
                                let _e2091_ = (_e2087_ * 499.99997f);
                                if (_e2088_ != _e2088_) {
                                    phi_8640_ = true;
                                } else {
                                    phi_8640_ = (0f >= _e2088_);
                                }
                                let _e2095_ = phi_8640_;
                                let _e2096_ = select(_e2088_, 0f, _e2095_);
                                if (_e2089_ != _e2089_) {
                                    phi_8655_ = true;
                                } else {
                                    phi_8655_ = (0f >= _e2089_);
                                }
                                let _e2100_ = phi_8655_;
                                let _e2101_ = select(_e2089_, 0f, _e2100_);
                                if (_e2090_ != _e2090_) {
                                    phi_8670_ = true;
                                } else {
                                    phi_8670_ = (0f >= _e2090_);
                                }
                                let _e2105_ = phi_8670_;
                                let _e2106_ = select(_e2090_, 0f, _e2105_);
                                if (_e2091_ != _e2091_) {
                                    phi_8685_ = true;
                                } else {
                                    phi_8685_ = (0f >= _e2091_);
                                }
                                let _e2110_ = phi_8685_;
                                let _e2111_ = select(_e2091_, 0f, _e2110_);
                                if (_e2096_ != _e2096_) {
                                    phi_8700_ = true;
                                } else {
                                    phi_8700_ = (1f <= _e2096_);
                                }
                                let _e2115_ = phi_8700_;
                                let _e2116_ = select(_e2096_, 1f, _e2115_);
                                if (_e2101_ != _e2101_) {
                                    phi_8715_ = true;
                                } else {
                                    phi_8715_ = (1f <= _e2101_);
                                }
                                let _e2120_ = phi_8715_;
                                let _e2121_ = select(_e2101_, 1f, _e2120_);
                                if (_e2106_ != _e2106_) {
                                    phi_8730_ = true;
                                } else {
                                    phi_8730_ = (1f <= _e2106_);
                                }
                                let _e2125_ = phi_8730_;
                                let _e2126_ = select(_e2106_, 1f, _e2125_);
                                if (_e2111_ != _e2111_) {
                                    phi_8745_ = true;
                                } else {
                                    phi_8745_ = (1f <= _e2111_);
                                }
                                let _e2130_ = phi_8745_;
                                let _e2131_ = select(_e2111_, 1f, _e2130_);
                                let _e2152_ = (_e2081_ - 0.002f);
                                let _e2153_ = (_e2083_ - 0.002f);
                                let _e2154_ = (_e2085_ - 0.002f);
                                let _e2155_ = (_e2087_ - 0.002f);
                                if (_e2152_ != _e2152_) {
                                    phi_8760_ = true;
                                } else {
                                    phi_8760_ = (0f >= _e2152_);
                                }
                                let _e2159_ = phi_8760_;
                                if (_e2153_ != _e2153_) {
                                    phi_8775_ = true;
                                } else {
                                    phi_8775_ = (0f >= _e2153_);
                                }
                                let _e2164_ = phi_8775_;
                                if (_e2154_ != _e2154_) {
                                    phi_8790_ = true;
                                } else {
                                    phi_8790_ = (0f >= _e2154_);
                                }
                                let _e2169_ = phi_8790_;
                                if (_e2155_ != _e2155_) {
                                    phi_8805_ = true;
                                } else {
                                    phi_8805_ = (0f >= _e2155_);
                                }
                                let _e2174_ = phi_8805_;
                                let _e2176_ = ((0.001f * (((_e2116_ * _e2116_) * _e2116_) * (2f - _e2116_))) + select(_e2152_, 0f, _e2159_));
                                let _e2177_ = ((0.001f * (((_e2121_ * _e2121_) * _e2121_) * (2f - _e2121_))) + select(_e2153_, 0f, _e2164_));
                                let _e2178_ = ((0.001f * (((_e2126_ * _e2126_) * _e2126_) * (2f - _e2126_))) + select(_e2154_, 0f, _e2169_));
                                let _e2179_ = ((0.001f * (((_e2131_ * _e2131_) * _e2131_) * (2f - _e2131_))) + select(_e2155_, 0f, _e2174_));
                                let _e2216_ = bitcast<u32>((((1f - (_e561_ * _e1976_)) * _e1994_) + (_e1976_ * select(((_e1576_ * _e2176_) + (_e561_ * (_e2036_ * (1f - (0.33333334f * (_e2036_ * _e2036_)))))), _e2176_, _e1766_))));
                                let _e2217_ = (_e2216_ & 2139095040u);
                                if (_e2217_ == 2139095040u) {
                                    phi_5175_ = true;
                                } else {
                                    phi_5175_ = (_e2217_ == 0u);
                                }
                                let _e2221_ = phi_5175_;
                                let _e2223_ = bitcast<f32>(select(_e2216_, 0u, _e2221_));
                                let _e2224_ = bitcast<u32>((((1f - (_e561_ * _e1981_)) * _e1997_) + (_e1981_ * select(((_e1576_ * _e2177_) + (_e561_ * (_e2041_ * (1f - (0.33333334f * (_e2041_ * _e2041_)))))), _e2177_, _e1766_))));
                                let _e2225_ = (_e2224_ & 2139095040u);
                                if (_e2225_ == 2139095040u) {
                                    phi_5191_ = true;
                                } else {
                                    phi_5191_ = (_e2225_ == 0u);
                                }
                                let _e2229_ = phi_5191_;
                                let _e2232_ = bitcast<u32>((((1f - (_e561_ * _e1986_)) * _e2000_) + (_e1986_ * select(((_e1576_ * _e2178_) + (_e561_ * (_e2046_ * (1f - (0.33333334f * (_e2046_ * _e2046_)))))), _e2178_, _e1766_))));
                                let _e2233_ = (_e2232_ & 2139095040u);
                                if (_e2233_ == 2139095040u) {
                                    phi_5207_ = true;
                                } else {
                                    phi_5207_ = (_e2233_ == 0u);
                                }
                                let _e2237_ = phi_5207_;
                                let _e2240_ = bitcast<u32>((((1f - (_e561_ * _e1991_)) * _e2003_) + (_e1991_ * select(((_e1576_ * _e2179_) + (_e561_ * (_e2051_ * (1f - (0.33333334f * (_e2051_ * _e2051_)))))), _e2179_, _e1766_))));
                                let _e2241_ = (_e2240_ & 2139095040u);
                                if (_e2241_ == 2139095040u) {
                                    phi_5223_ = true;
                                } else {
                                    phi_5223_ = (_e2241_ == 0u);
                                }
                                let _e2245_ = phi_5223_;
                                let _e2251_ = (0.5f * (_e1798_ + _e2223_));
                                let _e2258_ = (1024u + _e1372_.member_1_);
                                if (_e2258_ < 1536u) {
                                } else {
                                    phi_10759_ = true;
                                    break;
                                }
                                scan_scratch[_e2258_] = (_e1798_ + (_e567_ * (_e2251_ - _e1798_)));
                                let _e2261_ = (1280u + _e1372_.member_1_);
                                if (_e2261_ < 1536u) {
                                } else {
                                    phi_10759_ = true;
                                    break;
                                }
                                scan_scratch[_e2261_] = (_e2223_ + (_e567_ * (_e2251_ - _e2223_)));
                                phi_4118_ = type_23_(array<f32, 4>(_e2223_, bitcast<f32>(select(_e2224_, 0u, _e2229_)), bitcast<f32>(select(_e2232_, 0u, _e2237_)), bitcast<f32>(select(_e2240_, 0u, _e2245_))));
                                phi_4120_ = type_23_(array<f32, 4>(_e1798_, bitcast<f32>(select(_e1799_, 0u, _e1804_)), bitcast<f32>(select(_e1807_, 0u, _e1812_)), bitcast<f32>(select(_e1815_, 0u, _e1820_))));
                            } else {
                                phi_4118_ = type_23_();
                                phi_4120_ = type_23_();
                            }
                            let _e2265_ = phi_4118_;
                            let _e2267_ = phi_4120_;
                            phi_4114_ = _e1370_;
                            phi_4117_ = _e2265_;
                            phi_4119_ = _e2267_;
                            phi_10759_ = _e1308_;
                            if !(_e1376_) {
                                break;
                            }
                        }
                        let _e2270_ = phi_10759_;
                        phi_10964_ = _e2270_;
                        if _e2270_ {
                            break;
                        }
                        phi_11187_ = _e2270_;
                    } else {
                        phi_11187_ = _e1308_;
                    }
                    let _e2272_ = phi_11187_;
                    workgroupBarrier();
                    if _e157_ {
                        if _e887_ {
                        } else {
                            phi_10964_ = true;
                            break;
                        }
                        let _e2273_ = scan_scratch[_e886_];
                        phi_5311_ = _e2273_;
                    } else {
                        phi_5311_ = 0f;
                    }
                    let _e2275_ = phi_5311_;
                    if _e157_ {
                        if _e891_ {
                        } else {
                            phi_10964_ = true;
                            break;
                        }
                        let _e2276_ = scan_scratch[_e890_];
                        phi_5323_ = _e2276_;
                    } else {
                        phi_5323_ = 0f;
                    }
                    let _e2278_ = phi_5323_;
                    let _e2280_ = (1f - (_e777_ * _e2275_));
                    if (_e2280_ != _e2280_) {
                        phi_8820_ = true;
                    } else {
                        phi_8820_ = (0.05f >= _e2280_);
                    }
                    let _e2284_ = phi_8820_;
                    let _e2287_ = (1f - (_e777_ * _e2278_));
                    if (_e2287_ != _e2287_) {
                        phi_8835_ = true;
                    } else {
                        phi_8835_ = (0.05f >= _e2287_);
                    }
                    let _e2291_ = phi_8835_;
                    if _e157_ {
                        let _e2296_ = (((_e1110_.member * _e816_) * select(_e2280_, 0.05f, _e2284_)) + (_e855_ * _e2275_));
                        let _e2301_ = select(0f, _e2296_, (bitcast<f32>((bitcast<u32>(_e2296_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                        let _e2303_ = select(_e2301_, -4096f, (_e2301_ < -4096f));
                        phi_5361_ = select(_e2303_, 4096f, (_e2303_ > 4096f));
                    } else {
                        phi_5361_ = 0f;
                    }
                    let _e2307_ = phi_5361_;
                    if _e157_ {
                        let _e2311_ = (((_e1347_.member * _e816_) * select(_e2287_, 0.05f, _e2291_)) + (_e855_ * _e2278_));
                        let _e2316_ = select(0f, _e2311_, (bitcast<f32>((bitcast<u32>(_e2311_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                        let _e2318_ = select(_e2316_, -4096f, (_e2316_ < -4096f));
                        phi_5393_ = select(_e2318_, 4096f, (_e2318_ > 4096f));
                    } else {
                        phi_5393_ = 0f;
                    }
                    let _e2322_ = phi_5393_;
                    workgroupBarrier();
                    if _e871_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e869_] = _e2307_;
                    if _e875_ {
                    } else {
                        phi_10964_ = true;
                        break;
                    }
                    scan_scratch[_e874_] = _e2322_;
                    workgroupBarrier();
                    let _e2323_ = (_e111_ > 0u);
                    if _e2323_ {
                        if _e157_ {
                            let _e2324_ = (_e111_ - 1u);
                            if (_e2324_ < 1536u) {
                            } else {
                                phi_10964_ = true;
                                break;
                            }
                            let _e2327_ = scan_scratch[_e2324_];
                            phi_5422_ = _e2327_;
                        } else {
                            phi_5422_ = f32();
                        }
                        let _e2329_ = phi_5422_;
                        phi_5424_ = _e2329_;
                        phi_5425_ = select(true, false, _e157_);
                    } else {
                        phi_5424_ = f32();
                        phi_5425_ = true;
                    }
                    let _e2332_ = phi_5424_;
                    let _e2334_ = phi_5425_;
                    let _e2335_ = select(_e2332_, 0f, _e2334_);
                    if _e2323_ {
                        if _e157_ {
                            let _e2336_ = (_e111_ + 255u);
                            if (_e2336_ < 1536u) {
                            } else {
                                phi_10964_ = true;
                                break;
                            }
                            let _e2339_ = scan_scratch[_e2336_];
                            phi_5446_ = _e2339_;
                        } else {
                            phi_5446_ = f32();
                        }
                        let _e2341_ = phi_5446_;
                        phi_5448_ = _e2341_;
                        phi_5449_ = select(true, false, _e157_);
                    } else {
                        phi_5448_ = f32();
                        phi_5449_ = true;
                    }
                    let _e2344_ = phi_5448_;
                    let _e2346_ = phi_5449_;
                    let _e2347_ = select(_e2344_, 0f, _e2346_);
                    let _e2352_ = select(0f, _e2335_, (bitcast<f32>((bitcast<u32>(_e2335_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                    if (_e2352_ != _e2352_) {
                        phi_8850_ = true;
                    } else {
                        phi_8850_ = (-4096f >= _e2352_);
                    }
                    let _e2356_ = phi_8850_;
                    let _e2357_ = select(_e2352_, -4096f, _e2356_);
                    if (_e2357_ != _e2357_) {
                        phi_8910_ = true;
                    } else {
                        phi_8910_ = (4096f <= _e2357_);
                    }
                    let _e2361_ = phi_8910_;
                    let _e2362_ = select(_e2357_, 4096f, _e2361_);
                    let _e2367_ = select(0f, _e2307_, (bitcast<f32>((bitcast<u32>(_e2307_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                    if (_e2367_ != _e2367_) {
                        phi_8970_ = true;
                    } else {
                        phi_8970_ = (-4096f >= _e2367_);
                    }
                    let _e2371_ = phi_8970_;
                    let _e2372_ = select(_e2367_, -4096f, _e2371_);
                    if (_e2372_ != _e2372_) {
                        phi_9030_ = true;
                    } else {
                        phi_9030_ = (4096f <= _e2372_);
                    }
                    let _e2376_ = phi_9030_;
                    let _e2377_ = select(_e2372_, 4096f, _e2376_);
                    let _e2380_ = (1f + (_e2377_ * _e2377_));
                    let _e2381_ = (1f + (_e2362_ * _e2362_));
                    if (_e2380_ != _e2380_) {
                        phi_9090_ = true;
                    } else {
                        phi_9090_ = (0.000000000001f >= _e2380_);
                    }
                    let _e2385_ = phi_9090_;
                    let _e2386_ = select(_e2380_, 0.000000000001f, _e2385_);
                    let _e2387_ = (_e2386_ * 0.5f);
                    let _e2392_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2386_) >> bitcast<u32>(1i))));
                    let _e2396_ = (_e2392_ * (1.5f - (_e2387_ * (_e2392_ * _e2392_))));
                    let _e2400_ = (_e2396_ * (1.5f - (_e2387_ * (_e2396_ * _e2396_))));
                    let _e2404_ = (_e2400_ * (1.5f - (_e2387_ * (_e2400_ * _e2400_))));
                    if (_e2381_ != _e2381_) {
                        phi_9150_ = true;
                    } else {
                        phi_9150_ = (0.000000000001f >= _e2381_);
                    }
                    let _e2408_ = phi_9150_;
                    let _e2409_ = select(_e2381_, 0.000000000001f, _e2408_);
                    let _e2410_ = (_e2409_ * 0.5f);
                    let _e2415_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2409_) >> bitcast<u32>(1i))));
                    let _e2419_ = (_e2415_ * (1.5f - (_e2410_ * (_e2415_ * _e2415_))));
                    let _e2423_ = (_e2419_ * (1.5f - (_e2410_ * (_e2419_ * _e2419_))));
                    let _e2427_ = (_e2423_ * (1.5f - (_e2410_ * (_e2423_ * _e2423_))));
                    let _e2430_ = ((_e2380_ * _e2404_) + (_e2381_ * _e2427_));
                    let _e2433_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2430_)));
                    let _e2437_ = (_e2433_ + (_e2433_ * (1f - (_e2430_ * _e2433_))));
                    let _e2441_ = (_e2437_ + (_e2437_ * (1f - (_e2430_ * _e2437_))));
                    let _e2451_ = (((_e2377_ + _e2362_) * (_e2441_ + (_e2441_ * (1f - (_e2430_ * _e2441_))))) * (1f + (0.5f * (_e2404_ * _e2427_))));
                    let _e2454_ = bitcast<f32>((bitcast<u32>(_e2362_) & 2147483647u));
                    let _e2457_ = bitcast<f32>((bitcast<u32>(_e2377_) & 2147483647u));
                    if (_e2454_ != _e2454_) {
                        phi_9210_ = true;
                    } else {
                        phi_9210_ = (_e2457_ >= _e2454_);
                    }
                    let _e2461_ = phi_9210_;
                    if (_e2451_ != _e2451_) {
                        phi_9270_ = true;
                    } else {
                        phi_9270_ = (-1f >= _e2451_);
                    }
                    let _e2466_ = phi_9270_;
                    let _e2467_ = select(_e2451_, -1f, _e2466_);
                    if (_e2467_ != _e2467_) {
                        phi_9330_ = true;
                    } else {
                        phi_9330_ = (1f <= _e2467_);
                    }
                    let _e2471_ = phi_9330_;
                    let _e2479_ = select(0f, _e2347_, (bitcast<f32>((bitcast<u32>(_e2347_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                    if (_e2479_ != _e2479_) {
                        phi_9510_ = true;
                    } else {
                        phi_9510_ = (-4096f >= _e2479_);
                    }
                    let _e2483_ = phi_9510_;
                    let _e2484_ = select(_e2479_, -4096f, _e2483_);
                    if (_e2484_ != _e2484_) {
                        phi_9570_ = true;
                    } else {
                        phi_9570_ = (4096f <= _e2484_);
                    }
                    let _e2488_ = phi_9570_;
                    let _e2489_ = select(_e2484_, 4096f, _e2488_);
                    let _e2494_ = select(0f, _e2322_, (bitcast<f32>((bitcast<u32>(_e2322_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                    if (_e2494_ != _e2494_) {
                        phi_9630_ = true;
                    } else {
                        phi_9630_ = (-4096f >= _e2494_);
                    }
                    let _e2498_ = phi_9630_;
                    let _e2499_ = select(_e2494_, -4096f, _e2498_);
                    if (_e2499_ != _e2499_) {
                        phi_9690_ = true;
                    } else {
                        phi_9690_ = (4096f <= _e2499_);
                    }
                    let _e2503_ = phi_9690_;
                    let _e2504_ = select(_e2499_, 4096f, _e2503_);
                    let _e2507_ = (1f + (_e2504_ * _e2504_));
                    let _e2508_ = (1f + (_e2489_ * _e2489_));
                    if (_e2507_ != _e2507_) {
                        phi_9750_ = true;
                    } else {
                        phi_9750_ = (0.000000000001f >= _e2507_);
                    }
                    let _e2512_ = phi_9750_;
                    let _e2513_ = select(_e2507_, 0.000000000001f, _e2512_);
                    let _e2514_ = (_e2513_ * 0.5f);
                    let _e2519_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2513_) >> bitcast<u32>(1i))));
                    let _e2523_ = (_e2519_ * (1.5f - (_e2514_ * (_e2519_ * _e2519_))));
                    let _e2527_ = (_e2523_ * (1.5f - (_e2514_ * (_e2523_ * _e2523_))));
                    let _e2531_ = (_e2527_ * (1.5f - (_e2514_ * (_e2527_ * _e2527_))));
                    if (_e2508_ != _e2508_) {
                        phi_9810_ = true;
                    } else {
                        phi_9810_ = (0.000000000001f >= _e2508_);
                    }
                    let _e2535_ = phi_9810_;
                    let _e2536_ = select(_e2508_, 0.000000000001f, _e2535_);
                    let _e2537_ = (_e2536_ * 0.5f);
                    let _e2542_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2536_) >> bitcast<u32>(1i))));
                    let _e2546_ = (_e2542_ * (1.5f - (_e2537_ * (_e2542_ * _e2542_))));
                    let _e2550_ = (_e2546_ * (1.5f - (_e2537_ * (_e2546_ * _e2546_))));
                    let _e2554_ = (_e2550_ * (1.5f - (_e2537_ * (_e2550_ * _e2550_))));
                    let _e2557_ = ((_e2507_ * _e2531_) + (_e2508_ * _e2554_));
                    let _e2560_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2557_)));
                    let _e2564_ = (_e2560_ + (_e2560_ * (1f - (_e2557_ * _e2560_))));
                    let _e2568_ = (_e2564_ + (_e2564_ * (1f - (_e2557_ * _e2564_))));
                    let _e2578_ = (((_e2504_ + _e2489_) * (_e2568_ + (_e2568_ * (1f - (_e2557_ * _e2568_))))) * (1f + (0.5f * (_e2531_ * _e2554_))));
                    let _e2581_ = bitcast<f32>((bitcast<u32>(_e2489_) & 2147483647u));
                    let _e2584_ = bitcast<f32>((bitcast<u32>(_e2504_) & 2147483647u));
                    if (_e2581_ != _e2581_) {
                        phi_9870_ = true;
                    } else {
                        phi_9870_ = (_e2584_ >= _e2581_);
                    }
                    let _e2588_ = phi_9870_;
                    if (_e2578_ != _e2578_) {
                        phi_9930_ = true;
                    } else {
                        phi_9930_ = (-1f >= _e2578_);
                    }
                    let _e2593_ = phi_9930_;
                    let _e2594_ = select(_e2578_, -1f, _e2593_);
                    if (_e2594_ != _e2594_) {
                        phi_9990_ = true;
                    } else {
                        phi_9990_ = (1f <= _e2594_);
                    }
                    let _e2598_ = phi_9990_;
                    if _e157_ {
                        phi_6727_ = (_e200_ + select(select(_e2594_, 1f, _e2598_), 0f, (select(_e2581_, _e2584_, _e2588_) <= 0f)));
                        phi_6728_ = (_e202_ + select(select(_e2467_, 1f, _e2471_), 0f, (select(_e2454_, _e2457_, _e2461_) <= 0f)));
                    } else {
                        phi_6727_ = _e200_;
                        phi_6728_ = _e202_;
                    }
                    let _e2605_ = phi_6727_;
                    let _e2607_ = phi_6728_;
                    workgroupBarrier();
                    phi_10965_ = _e2272_;
                    phi_305_ = _e2605_;
                    phi_307_ = _e2607_;
                } else {
                    phi_10965_ = _e196_;
                    phi_305_ = f32();
                    phi_307_ = f32();
                }
                let _e2609_ = phi_10965_;
                let _e2611_ = phi_305_;
                let _e2613_ = phi_307_;
                phi_10604_ = _e2609_;
                phi_301_ = _e215_;
                phi_304_ = _e2611_;
                phi_306_ = _e2613_;
                phi_10964_ = _e2609_;
                if !(_e221_) {
                    break;
                }
            }
            let _e2616_ = phi_10964_;
            if _e2616_ {
                break;
            }
            if _e157_ {
                if (_e116_ == 0u) {
                    phi_6742_ = 0u;
                } else {
                    let _e2618_ = (_e116_ - 1u);
                    phi_6742_ = select(_e2618_, _e159_, (_e159_ < _e2618_));
                }
                let _e2622_ = phi_6742_;
                if (_e2622_ < _e116_) {
                } else {
                    break;
                }
                let _e2627_ = target_audio.member[_e2622_].x;
                let _e2631_ = target_audio.member[_e2622_].y;
                let _e2632_ = bitcast<u32>(_e2627_);
                let _e2633_ = (_e2632_ & 2139095040u);
                if (_e2633_ == 2139095040u) {
                    phi_6765_ = true;
                } else {
                    phi_6765_ = (_e2633_ == 0u);
                }
                let _e2637_ = phi_6765_;
                let _e2640_ = bitcast<u32>(_e2631_);
                let _e2641_ = (_e2640_ & 2139095040u);
                if (_e2641_ == 2139095040u) {
                    phi_6781_ = true;
                } else {
                    phi_6781_ = (_e2641_ == 0u);
                }
                let _e2645_ = phi_6781_;
                phi_6789_ = vec2<f32>(bitcast<f32>(select(_e2632_, 0u, _e2637_)), bitcast<f32>(select(_e2640_, 0u, _e2645_)));
            } else {
                phi_6789_ = vec2<f32>(0f, 0f);
            }
            let _e2650_ = phi_6789_;
            if _e157_ {
                let _e2652_ = local;
                let _e2654_ = local_1_;
                let _e2657_ = local_2_;
                let _e2659_ = local_3_;
                let _e2662_ = bitcast<u32>(((_e2652_ * _e2654_) + (_e2657_ * _e2659_)));
                let _e2663_ = (_e2662_ & 2139095040u);
                if (_e2663_ == 2139095040u) {
                    phi_6806_ = true;
                } else {
                    phi_6806_ = (_e2663_ == 0u);
                }
                let _e2667_ = phi_6806_;
                phi_6812_ = bitcast<f32>(select(_e2662_, 0u, _e2667_));
            } else {
                phi_6812_ = 0f;
            }
            let _e2671_ = phi_6812_;
            if _e157_ {
                let _e2677_ = bitcast<u32>(((_e2650_.x * _e2650_.x) + (_e2650_.y * _e2650_.y)));
                let _e2678_ = (_e2677_ & 2139095040u);
                if (_e2678_ == 2139095040u) {
                    phi_6833_ = true;
                } else {
                    phi_6833_ = (_e2678_ == 0u);
                }
                let _e2682_ = phi_6833_;
                phi_6839_ = bitcast<f32>(select(_e2677_, 0u, _e2682_));
            } else {
                phi_6839_ = 0f;
            }
            let _e2686_ = phi_6839_;
            if _e157_ {
                let _e2689_ = local_4_;
                let _e2693_ = local_5_;
                let _e2696_ = bitcast<u32>(((_e2689_ * _e2650_.x) + (_e2693_ * _e2650_.y)));
                let _e2697_ = (_e2696_ & 2139095040u);
                if (_e2697_ == 2139095040u) {
                    phi_6858_ = true;
                } else {
                    phi_6858_ = (_e2697_ == 0u);
                }
                let _e2701_ = phi_6858_;
                phi_6864_ = bitcast<f32>(select(_e2696_, 0u, _e2701_));
            } else {
                phi_6864_ = 0f;
            }
            let _e2705_ = phi_6864_;
            let _e2706_ = bitcast<u32>(_e2671_);
            let _e2707_ = (_e2706_ & 2139095040u);
            if (_e2707_ == 2139095040u) {
                phi_6875_ = true;
            } else {
                phi_6875_ = (_e2707_ == 0u);
            }
            let _e2711_ = phi_6875_;
            let _e2714_ = bitcast<u32>(_e2686_);
            let _e2715_ = (_e2714_ & 2139095040u);
            if (_e2715_ == 2139095040u) {
                phi_6891_ = true;
            } else {
                phi_6891_ = (_e2715_ == 0u);
            }
            let _e2719_ = phi_6891_;
            let _e4254 = subgroupAdd(bitcast<f32>(select(_e2706_, 0u, _e2711_)));
            let _e4258 = subgroupAdd(bitcast<f32>(select(_e2714_, 0u, _e2719_)));
            let _e2724_ = (_e112_ == 0u);
            let _e2728_ = select(255u, _e111_, (_e111_ < 255u));
            let _e2729_ = (_e2728_ < 256u);
            if _e2729_ {
            } else {
                break;
            }
            err_scratch[_e2728_] = select(0f, _e4254, _e2724_);
            if _e2729_ {
            } else {
                break;
            }
            tgt_scratch[_e2728_] = select(0f, _e4258, _e2724_);
            workgroupBarrier();
            phi_6929_ = 128u;
            loop {
                let _e2733_ = phi_6929_;
                let _e2734_ = (_e2733_ > 0u);
                if _e2734_ {
                    if (_e111_ < _e2733_) {
                        let _e2736_ = (_e111_ + _e2733_);
                        let _e2737_ = (_e2736_ < 256u);
                        if _e2737_ {
                        } else {
                            phi_11196_ = true;
                            break;
                        }
                        let _e2739_ = err_scratch[_e2736_];
                        let _e2740_ = (_e111_ < 256u);
                        if _e2740_ {
                        } else {
                            phi_11196_ = true;
                            break;
                        }
                        let _e2742_ = err_scratch[_e111_];
                        err_scratch[_e111_] = (_e2742_ + _e2739_);
                        if _e2737_ {
                        } else {
                            phi_11196_ = true;
                            break;
                        }
                        let _e2745_ = tgt_scratch[_e2736_];
                        if _e2740_ {
                        } else {
                            phi_11196_ = true;
                            break;
                        }
                        let _e2747_ = tgt_scratch[_e111_];
                        tgt_scratch[_e111_] = (_e2747_ + _e2745_);
                    }
                    workgroupBarrier();
                    phi_6930_ = (_e2733_ >> bitcast<u32>(1i));
                } else {
                    phi_6930_ = u32();
                }
                let _e2752_ = phi_6930_;
                phi_6929_ = _e2752_;
                phi_11196_ = _e2616_;
                if !(_e2734_) {
                    break;
                }
            }
            let _e2755_ = phi_11196_;
            if _e2755_ {
                break;
            }
            let _e2757_ = err_scratch[0];
            let _e2758_ = bitcast<u32>(_e2757_);
            let _e2759_ = (_e2758_ & 2139095040u);
            if (_e2759_ == 2139095040u) {
                phi_6990_ = true;
            } else {
                phi_6990_ = (_e2759_ == 0u);
            }
            let _e2763_ = phi_6990_;
            let _e2767_ = tgt_scratch[0];
            let _e2768_ = bitcast<u32>(_e2767_);
            let _e2769_ = (_e2768_ & 2139095040u);
            if (_e2769_ == 2139095040u) {
                phi_7008_ = true;
            } else {
                phi_7008_ = (_e2769_ == 0u);
            }
            let _e2773_ = phi_7008_;
            workgroupBarrier();
            let _e2776_ = bitcast<u32>(_e2705_);
            let _e2777_ = (_e2776_ & 2139095040u);
            if (_e2777_ == 2139095040u) {
                phi_7024_ = true;
            } else {
                phi_7024_ = (_e2777_ == 0u);
            }
            let _e2781_ = phi_7024_;
            let _e4350 = subgroupAdd(bitcast<f32>(select(_e2776_, 0u, _e2781_)));
            if _e2729_ {
            } else {
                break;
            }
            err_scratch[_e2728_] = select(0f, _e4350, _e2724_);
            workgroupBarrier();
            phi_7054_ = 128u;
            loop {
                let _e2787_ = phi_7054_;
                let _e2788_ = (_e2787_ > 0u);
                if _e2788_ {
                    if (_e111_ < _e2787_) {
                        let _e2790_ = (_e111_ < 256u);
                        if _e2790_ {
                        } else {
                            phi_11223_ = true;
                            break;
                        }
                        let _e2792_ = err_scratch[_e111_];
                        let _e2793_ = (_e111_ + _e2787_);
                        if (_e2793_ < 256u) {
                        } else {
                            phi_11223_ = true;
                            break;
                        }
                        let _e2796_ = err_scratch[_e2793_];
                        if _e2790_ {
                        } else {
                            phi_11223_ = true;
                            break;
                        }
                        err_scratch[_e111_] = (_e2792_ + _e2796_);
                    }
                    workgroupBarrier();
                    phi_7055_ = (_e2787_ >> bitcast<u32>(1i));
                } else {
                    phi_7055_ = u32();
                }
                let _e2801_ = phi_7055_;
                phi_7054_ = _e2801_;
                phi_11223_ = _e2755_;
                if !(_e2788_) {
                    break;
                }
            }
            let _e2804_ = phi_11223_;
            if _e2804_ {
                break;
            }
            let _e2805_ = err_scratch[0];
            let _e2806_ = bitcast<u32>(_e2805_);
            let _e2807_ = (_e2806_ & 2139095040u);
            if (_e2807_ == 2139095040u) {
                phi_7102_ = true;
            } else {
                phi_7102_ = (_e2807_ == 0u);
            }
            let _e2811_ = phi_7102_;
            let _e2813_ = bitcast<f32>(select(_e2806_, 0u, _e2811_));
            workgroupBarrier();
            if (_e111_ == 0u) {
                if (_e110_.x < _e128_) {
                    if (_e110_.y < _e148_) {
                        if (_e110_.z < select(1u, _e139_, (1u < _e139_))) {
                            let _e2820_ = uniforms.member.member_5_;
                            if ((bitcast<u32>(_e2820_) & 2139095040u) != 2139095040u) {
                                let _e2824_ = (_e2820_ > 0.000000000001f);
                                phi_7142_ = select(f32(), _e2820_, _e2824_);
                                phi_7143_ = select(true, false, _e2824_);
                            } else {
                                phi_7142_ = f32();
                                phi_7143_ = true;
                            }
                            let _e2828_ = phi_7142_;
                            let _e2830_ = phi_7143_;
                            let _e2831_ = select(_e2828_, 0.000000000001f, _e2830_);
                            let _e2832_ = (bitcast<f32>(select(_e2758_, 0u, _e2763_)) + _e2831_);
                            if ((bitcast<u32>(_e2832_) & 2139095040u) != 2139095040u) {
                                let _e2836_ = (_e2832_ <= 0f);
                                if _e2836_ {
                                    phi_7241_ = f32();
                                } else {
                                    if (_e2832_ < 0.00001f) {
                                        let _e2868_ = (select(0.000000000000000000000001f, _e2832_, (_e2832_ > 0.000000000000000000000001f)) * 18446744000000000000f);
                                        if (_e2868_ != _e2868_) {
                                            phi_10230_ = true;
                                        } else {
                                            phi_10230_ = (0.000001f >= _e2868_);
                                        }
                                        let _e2872_ = phi_10230_;
                                        let _e2873_ = select(_e2868_, 0.000001f, _e2872_);
                                        let _e2876_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2873_)));
                                        let _e2880_ = (_e2876_ + (_e2876_ * (1f - (_e2873_ * _e2876_))));
                                        let _e2884_ = (_e2880_ + (_e2880_ * (1f - (_e2873_ * _e2880_))));
                                        let _e2890_ = bitcast<u32>(((_e2884_ + (_e2884_ * (1f - (_e2873_ * _e2884_)))) * 18446744000000000000f));
                                        let _e2891_ = (_e2890_ & 2139095040u);
                                        if (_e2891_ == 2139095040u) {
                                            phi_7199_ = true;
                                        } else {
                                            phi_7199_ = (_e2891_ == 0u);
                                        }
                                        let _e2895_ = phi_7199_;
                                        phi_7240_ = bitcast<f32>(select(_e2890_, 0u, _e2895_));
                                    } else {
                                        if (_e2832_ != _e2832_) {
                                            phi_10170_ = true;
                                        } else {
                                            phi_10170_ = (0.000001f >= _e2832_);
                                        }
                                        let _e2841_ = phi_10170_;
                                        let _e2842_ = select(_e2832_, 0.000001f, _e2841_);
                                        let _e2845_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2842_)));
                                        let _e2849_ = (_e2845_ + (_e2845_ * (1f - (_e2842_ * _e2845_))));
                                        let _e2853_ = (_e2849_ + (_e2849_ * (1f - (_e2842_ * _e2849_))));
                                        let _e2858_ = bitcast<u32>((_e2853_ + (_e2853_ * (1f - (_e2842_ * _e2853_)))));
                                        let _e2859_ = (_e2858_ & 2139095040u);
                                        if (_e2859_ == 2139095040u) {
                                            phi_7234_ = true;
                                        } else {
                                            phi_7234_ = (_e2859_ == 0u);
                                        }
                                        let _e2863_ = phi_7234_;
                                        phi_7240_ = bitcast<f32>(select(_e2858_, 0u, _e2863_));
                                    }
                                    let _e2899_ = phi_7240_;
                                    phi_7241_ = _e2899_;
                                }
                                let _e2901_ = phi_7241_;
                                phi_7242_ = _e2901_;
                                phi_7243_ = _e2836_;
                            } else {
                                phi_7242_ = f32();
                                phi_7243_ = true;
                            }
                            let _e2903_ = phi_7242_;
                            let _e2905_ = phi_7243_;
                            let _e2907_ = (bitcast<f32>(select(_e2768_, 0u, _e2773_)) + _e2831_);
                            if ((bitcast<u32>(_e2907_) & 2139095040u) != 2139095040u) {
                                let _e2911_ = (_e2907_ <= 0f);
                                if _e2911_ {
                                    phi_7341_ = f32();
                                } else {
                                    if (_e2907_ < 0.00001f) {
                                        let _e2943_ = (select(0.000000000000000000000001f, _e2907_, (_e2907_ > 0.000000000000000000000001f)) * 18446744000000000000f);
                                        if (_e2943_ != _e2943_) {
                                            phi_10350_ = true;
                                        } else {
                                            phi_10350_ = (0.000001f >= _e2943_);
                                        }
                                        let _e2947_ = phi_10350_;
                                        let _e2948_ = select(_e2943_, 0.000001f, _e2947_);
                                        let _e2951_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2948_)));
                                        let _e2955_ = (_e2951_ + (_e2951_ * (1f - (_e2948_ * _e2951_))));
                                        let _e2959_ = (_e2955_ + (_e2955_ * (1f - (_e2948_ * _e2955_))));
                                        let _e2965_ = bitcast<u32>(((_e2959_ + (_e2959_ * (1f - (_e2948_ * _e2959_)))) * 18446744000000000000f));
                                        let _e2966_ = (_e2965_ & 2139095040u);
                                        if (_e2966_ == 2139095040u) {
                                            phi_7299_ = true;
                                        } else {
                                            phi_7299_ = (_e2966_ == 0u);
                                        }
                                        let _e2970_ = phi_7299_;
                                        phi_7340_ = bitcast<f32>(select(_e2965_, 0u, _e2970_));
                                    } else {
                                        if (_e2907_ != _e2907_) {
                                            phi_10290_ = true;
                                        } else {
                                            phi_10290_ = (0.000001f >= _e2907_);
                                        }
                                        let _e2916_ = phi_10290_;
                                        let _e2917_ = select(_e2907_, 0.000001f, _e2916_);
                                        let _e2920_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2917_)));
                                        let _e2924_ = (_e2920_ + (_e2920_ * (1f - (_e2917_ * _e2920_))));
                                        let _e2928_ = (_e2924_ + (_e2924_ * (1f - (_e2917_ * _e2924_))));
                                        let _e2933_ = bitcast<u32>((_e2928_ + (_e2928_ * (1f - (_e2917_ * _e2928_)))));
                                        let _e2934_ = (_e2933_ & 2139095040u);
                                        if (_e2934_ == 2139095040u) {
                                            phi_7334_ = true;
                                        } else {
                                            phi_7334_ = (_e2934_ == 0u);
                                        }
                                        let _e2938_ = phi_7334_;
                                        phi_7340_ = bitcast<f32>(select(_e2933_, 0u, _e2938_));
                                    }
                                    let _e2974_ = phi_7340_;
                                    phi_7341_ = _e2974_;
                                }
                                let _e2976_ = phi_7341_;
                                phi_7342_ = _e2976_;
                                phi_7343_ = _e2911_;
                            } else {
                                phi_7342_ = f32();
                                phi_7343_ = true;
                            }
                            let _e2978_ = phi_7342_;
                            let _e2980_ = phi_7343_;
                            let _e2985_ = bitcast<u32>(((_e2813_ * select(_e2903_, 0f, _e2905_)) * (_e2813_ * select(_e2978_, 0f, _e2980_))));
                            let _e2986_ = (_e2985_ & 2139095040u);
                            if (_e2986_ == 2139095040u) {
                                phi_7361_ = true;
                            } else {
                                phi_7361_ = (_e2986_ == 0u);
                            }
                            let _e2990_ = phi_7361_;
                            let _e2993_ = (1f - bitcast<f32>(select(_e2985_, 0u, _e2990_)));
                            let _e2994_ = bitcast<u32>(_e2993_);
                            let _e2995_ = (_e2994_ & 2139095040u);
                            let _e2996_ = (_e2995_ == 2139095040u);
                            if _e2996_ {
                                if ((_e2994_ & 2147483647u) > 2139095040u) {
                                    phi_7412_ = f32();
                                    phi_7413_ = true;
                                } else {
                                    let _e3011_ = ((_e2994_ & 2147483648u) == 0u);
                                    if _e3011_ {
                                        phi_7410_ = 1f;
                                    } else {
                                        phi_7410_ = f32();
                                    }
                                    let _e3013_ = phi_7410_;
                                    phi_7412_ = _e3013_;
                                    phi_7413_ = select(true, false, _e3011_);
                                }
                                let _e3016_ = phi_7412_;
                                let _e3018_ = phi_7413_;
                                phi_7492_ = select(_e3016_, 0f, _e3018_);
                            } else {
                                if (_e2993_ < 0f) {
                                    phi_7491_ = 0f;
                                } else {
                                    if (_e2993_ > 1f) {
                                        phi_7490_ = 1f;
                                    } else {
                                        if _e2996_ {
                                            phi_7484_ = true;
                                        } else {
                                            phi_7484_ = (_e2995_ == 0u);
                                        }
                                        let _e3001_ = phi_7484_;
                                        phi_7490_ = bitcast<f32>(select(_e2994_, 0u, _e3001_));
                                    }
                                    let _e3005_ = phi_7490_;
                                    phi_7491_ = _e3005_;
                                }
                                let _e3007_ = phi_7491_;
                                phi_7492_ = _e3007_;
                            }
                            let _e3021_ = phi_7492_;
                            let _e3025_ = ((((_e110_.z * _e128_) + _e110_.x) * _e148_) + _e110_.y);
                            if (_e120_ == 0u) {
                                phi_7507_ = 0u;
                            } else {
                                let _e3027_ = (_e120_ - 1u);
                                phi_7507_ = select(_e3027_, _e3025_, (_e3025_ < _e3027_));
                            }
                            let _e3031_ = phi_7507_;
                            if (_e3031_ < _e120_) {
                            } else {
                                break;
                            }
                            seed_losses.member[_e3031_] = _e3021_;
                        }
                    }
                }
            }
            break;
        }
    }
    return;
}

@compute @workgroup_size(256, 1, 1) 
fn prescreen_population(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(subgroup_invocation_id) sg_lid: u32) {
    wg_id_1_ = wg_id;
    lid_1_ = lid;
    sg_lid_1_ = sg_lid;
    function_();
    return;
}
