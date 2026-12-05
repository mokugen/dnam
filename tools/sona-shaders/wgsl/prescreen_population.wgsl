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
    var phi_219_: u32;
    var phi_226_: u32;
    var phi_249_: u32;
    var phi_272_: bool;
    var phi_288_: bool;
    var phi_296_: vec2<f32>;
    var phi_10137_: bool;
    var phi_299_: type_15_;
    var phi_302_: f32;
    var phi_304_: f32;
    var phi_300_: type_15_;
    var phi_327_: type_15_;
    var phi_345_: u32;
    var phi_356_: u32;
    var phi_368_: u32;
    var phi_387_: u32;
    var phi_420_: f32;
    var phi_426_: f32;
    var phi_7198_: bool;
    var phi_594_: bool;
    var phi_600_: f32;
    var phi_601_: f32;
    var phi_520_: f32;
    var phi_522_: f32;
    var phi_523_: bool;
    var phi_543_: f32;
    var phi_602_: f32;
    var phi_603_: f32;
    var phi_7213_: bool;
    var phi_689_: bool;
    var phi_7273_: bool;
    var phi_654_: bool;
    var phi_695_: f32;
    var phi_696_: f32;
    var phi_697_: f32;
    var phi_698_: bool;
    var phi_714_: u32;
    var phi_732_: bool;
    var phi_749_: u32;
    var phi_767_: bool;
    var phi_784_: u32;
    var phi_802_: bool;
    var phi_819_: u32;
    var phi_837_: bool;
    var phi_854_: u32;
    var phi_872_: bool;
    var phi_889_: u32;
    var phi_907_: bool;
    var phi_7333_: bool;
    var phi_7393_: bool;
    var phi_7453_: bool;
    var phi_1498_: bool;
    var phi_1504_: f32;
    var phi_1505_: f32;
    var phi_1424_: f32;
    var phi_1426_: f32;
    var phi_1427_: bool;
    var phi_1506_: f32;
    var phi_1518_: u32;
    var phi_1536_: bool;
    var phi_1553_: u32;
    var phi_1571_: bool;
    var phi_1588_: u32;
    var phi_1606_: bool;
    var phi_1623_: u32;
    var phi_1641_: bool;
    var phi_1658_: u32;
    var phi_1782_: bool;
    var phi_1788_: f32;
    var phi_1789_: f32;
    var phi_1708_: f32;
    var phi_1710_: f32;
    var phi_1711_: bool;
    var phi_1731_: f32;
    var phi_1790_: f32;
    var phi_1802_: u32;
    var phi_1926_: bool;
    var phi_1932_: f32;
    var phi_1933_: f32;
    var phi_1852_: f32;
    var phi_1854_: f32;
    var phi_1855_: bool;
    var phi_1875_: f32;
    var phi_1934_: f32;
    var phi_1946_: u32;
    var phi_2070_: bool;
    var phi_2076_: f32;
    var phi_2077_: f32;
    var phi_1996_: f32;
    var phi_1998_: f32;
    var phi_1999_: bool;
    var phi_2019_: f32;
    var phi_2078_: f32;
    var phi_2090_: u32;
    var phi_2214_: bool;
    var phi_2220_: f32;
    var phi_2221_: f32;
    var phi_2140_: f32;
    var phi_2142_: f32;
    var phi_2143_: bool;
    var phi_2163_: f32;
    var phi_2222_: f32;
    var phi_2244_: type_22_;
    var phi_2304_: u32;
    var phi_2305_: u32;
    var phi_9933_: bool;
    var phi_2567_: u32;
    var phi_2568_: u32;
    var phi_10242_: bool;
    var phi_3110_: bool;
    var phi_3126_: bool;
    var phi_3134_: type_21_;
    var phi_3157_: type_22_;
    var phi_3217_: u32;
    var phi_3218_: u32;
    var phi_10257_: bool;
    var phi_3480_: u32;
    var phi_3481_: u32;
    var phi_10277_: bool;
    var phi_4023_: bool;
    var phi_4039_: bool;
    var phi_4047_: type_21_;
    var phi_4112_: type_15_;
    var phi_4115_: type_23_;
    var phi_4117_: type_23_;
    var phi_4113_: type_15_;
    var phi_4140_: type_15_;
    var phi_4193_: bool;
    var phi_4209_: bool;
    var phi_4225_: bool;
    var phi_4241_: bool;
    var phi_7513_: bool;
    var phi_7528_: bool;
    var phi_7543_: bool;
    var phi_7558_: bool;
    var phi_7573_: bool;
    var phi_7588_: bool;
    var phi_7603_: bool;
    var phi_7618_: bool;
    var phi_7633_: bool;
    var phi_7648_: bool;
    var phi_7663_: bool;
    var phi_7678_: bool;
    var phi_7693_: bool;
    var phi_7708_: bool;
    var phi_7723_: bool;
    var phi_7738_: bool;
    var phi_7753_: bool;
    var phi_7768_: bool;
    var phi_7783_: bool;
    var phi_7798_: bool;
    var phi_7813_: bool;
    var phi_7828_: bool;
    var phi_7843_: bool;
    var phi_7858_: bool;
    var phi_7873_: bool;
    var phi_7888_: bool;
    var phi_7903_: bool;
    var phi_7918_: bool;
    var phi_7933_: bool;
    var phi_7948_: bool;
    var phi_7963_: bool;
    var phi_7978_: bool;
    var phi_4648_: bool;
    var phi_4664_: bool;
    var phi_4680_: bool;
    var phi_4696_: bool;
    var phi_4718_: bool;
    var phi_4734_: bool;
    var phi_4750_: bool;
    var phi_4766_: bool;
    var phi_7993_: bool;
    var phi_8008_: bool;
    var phi_8023_: bool;
    var phi_8038_: bool;
    var phi_8053_: bool;
    var phi_8068_: bool;
    var phi_8083_: bool;
    var phi_8098_: bool;
    var phi_8113_: bool;
    var phi_8128_: bool;
    var phi_8143_: bool;
    var phi_8158_: bool;
    var phi_8173_: bool;
    var phi_8188_: bool;
    var phi_8203_: bool;
    var phi_8218_: bool;
    var phi_8233_: bool;
    var phi_8248_: bool;
    var phi_8263_: bool;
    var phi_8278_: bool;
    var phi_8293_: bool;
    var phi_8308_: bool;
    var phi_8323_: bool;
    var phi_8338_: bool;
    var phi_8353_: bool;
    var phi_8368_: bool;
    var phi_8383_: bool;
    var phi_8398_: bool;
    var phi_8413_: bool;
    var phi_8428_: bool;
    var phi_8443_: bool;
    var phi_8458_: bool;
    var phi_5173_: bool;
    var phi_5189_: bool;
    var phi_5205_: bool;
    var phi_5221_: bool;
    var phi_4116_: type_23_;
    var phi_4118_: type_23_;
    var phi_10292_: bool;
    var phi_10720_: bool;
    var phi_5309_: f32;
    var phi_5321_: f32;
    var phi_8473_: bool;
    var phi_8488_: bool;
    var phi_5359_: f32;
    var phi_5391_: f32;
    var phi_5420_: f32;
    var phi_5422_: f32;
    var phi_5423_: bool;
    var phi_5444_: f32;
    var phi_5446_: f32;
    var phi_5447_: bool;
    var phi_8503_: bool;
    var phi_8563_: bool;
    var phi_8623_: bool;
    var phi_8683_: bool;
    var phi_8743_: bool;
    var phi_8803_: bool;
    var phi_8863_: bool;
    var phi_8923_: bool;
    var phi_8983_: bool;
    var phi_9163_: bool;
    var phi_9223_: bool;
    var phi_9283_: bool;
    var phi_9343_: bool;
    var phi_9403_: bool;
    var phi_9463_: bool;
    var phi_9523_: bool;
    var phi_9583_: bool;
    var phi_9643_: bool;
    var phi_6725_: f32;
    var phi_6726_: f32;
    var phi_10498_: bool;
    var phi_303_: f32;
    var phi_305_: f32;
    var phi_10497_: bool;
    var phi_6740_: u32;
    var phi_6763_: bool;
    var phi_6779_: bool;
    var phi_6787_: vec2<f32>;
    var local: f32;
    var phi_6793_: f32;
    var local_1_: f32;
    var phi_6799_: f32;
    var phi_6816_: bool;
    var phi_6822_: f32;
    var phi_6843_: bool;
    var phi_6849_: f32;
    var phi_6860_: bool;
    var phi_6876_: bool;
    var phi_6906_: u32;
    var phi_6907_: u32;
    var phi_10729_: bool;
    var phi_6967_: bool;
    var phi_6985_: bool;
    var phi_7025_: f32;
    var phi_7026_: bool;
    var phi_9823_: bool;
    var phi_7117_: bool;
    var phi_9883_: bool;
    var phi_7082_: bool;
    var phi_7123_: f32;
    var phi_7124_: f32;
    var phi_7125_: f32;
    var phi_7126_: bool;
    var phi_7142_: bool;
    var phi_7162_: u32;

    switch bitcast<i32>(0u) {
        default: {
            let _e109_ = wg_id_1_;
            let _e110_ = lid_1_;
            let _e112_ = arrayLength((&input_audio.member));
            let _e114_ = arrayLength((&target_audio.member));
            let _e116_ = arrayLength((&seed_params.member));
            let _e118_ = arrayLength((&seed_losses.member));
            let _e124_ = uniforms.member.member;
            let _e126_ = select(1u, _e124_, (1u < _e124_));
            let _e129_ = uniforms.member.member_1_;
            let _e132_ = uniforms.member.member_2_;
            let _e134_ = select(1u, _e132_, (1u < _e132_));
            let _e137_ = uniforms.member.member_3_;
            if (_e129_ == 0u) {
                phi_219_ = 1u;
            } else {
                phi_219_ = (((_e129_ - 1u) >> bitcast<u32>(8i)) + 1u);
            }
            let _e146_ = phi_219_;
            let _e147_ = (_e109_.y * 256u);
            if (_e129_ > _e147_) {
                phi_226_ = (_e129_ - _e147_);
            } else {
                phi_226_ = 0u;
            }
            let _e151_ = phi_226_;
            let _e154_ = (_e147_ + _e110_);
            let _e155_ = (_e154_ < _e129_);
            let _e157_ = ((_e109_.z * _e129_) + _e154_);
            if _e155_ {
                if (_e112_ == 0u) {
                    phi_249_ = 0u;
                } else {
                    let _e159_ = (_e112_ - 1u);
                    phi_249_ = select(_e159_, _e157_, (_e157_ < _e159_));
                }
                let _e163_ = phi_249_;
                if (_e163_ < _e112_) {
                } else {
                    break;
                }
                let _e168_ = input_audio.member[_e163_].x;
                let _e172_ = input_audio.member[_e163_].y;
                let _e173_ = bitcast<u32>(_e168_);
                let _e174_ = (_e173_ & 2139095040u);
                if (_e174_ == 2139095040u) {
                    phi_272_ = true;
                } else {
                    phi_272_ = (_e174_ == 0u);
                }
                let _e178_ = phi_272_;
                let _e181_ = bitcast<u32>(_e172_);
                let _e182_ = (_e181_ & 2139095040u);
                if (_e182_ == 2139095040u) {
                    phi_288_ = true;
                } else {
                    phi_288_ = (_e182_ == 0u);
                }
                let _e186_ = phi_288_;
                phi_296_ = vec2<f32>(bitcast<f32>(select(_e173_, 0u, _e178_)), bitcast<f32>(select(_e181_, 0u, _e186_)));
            } else {
                phi_296_ = vec2<f32>(0f, 0f);
            }
            let _e191_ = phi_296_;
            phi_10137_ = false;
            phi_299_ = type_15_(0u, _e134_);
            phi_302_ = 0f;
            phi_304_ = 0f;
            loop {
                let _e194_ = phi_10137_;
                let _e196_ = phi_299_;
                let _e198_ = phi_302_;
                let _e200_ = phi_304_;
                local = _e200_;
                local_1_ = _e198_;
                if (_e196_.member < _e196_.member_1_) {
                    phi_300_ = type_15_((_e196_.member + 1u), _e196_.member_1_);
                    phi_327_ = type_15_(1u, _e196_.member);
                } else {
                    phi_300_ = _e196_;
                    phi_327_ = type_15_(0u, u32());
                }
                let _e213_ = phi_300_;
                let _e215_ = phi_327_;
                let _e219_ = (bitcast<i32>(_e215_.member) != 0i);
                if _e219_ {
                    if (_e126_ == 0u) {
                        phi_345_ = 0u;
                    } else {
                        let _e221_ = (_e126_ - 1u);
                        phi_345_ = select(_e221_, _e109_.x, (_e109_.x < _e221_));
                    }
                    let _e225_ = phi_345_;
                    if (_e116_ >= ((_e126_ * _e134_) * 16u)) {
                        phi_356_ = (((_e225_ * _e134_) + _e215_.member_1_) * 16u);
                    } else {
                        phi_356_ = (_e225_ * 16u);
                    }
                    let _e234_ = phi_356_;
                    let _e235_ = (_e116_ == 0u);
                    if _e235_ {
                        phi_368_ = 0u;
                    } else {
                        let _e236_ = (_e116_ - 1u);
                        phi_368_ = select(_e236_, _e234_, (_e234_ < _e236_));
                    }
                    let _e240_ = phi_368_;
                    if (_e240_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e244_ = seed_params.member[_e240_];
                    let _e245_ = (_e234_ + 1u);
                    if _e235_ {
                        phi_387_ = 0u;
                    } else {
                        let _e246_ = (_e116_ - 1u);
                        phi_387_ = select(_e246_, _e245_, (_e245_ < _e246_));
                    }
                    let _e250_ = phi_387_;
                    if (_e250_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e254_ = seed_params.member[_e250_];
                    let _e258_ = select(0.001f, _e244_, ((bitcast<u32>(_e244_) & 2139095040u) != 2139095040u));
                    if (_e258_ != _e258_) {
                        phi_420_ = 0.00001f;
                    } else {
                        let _e261_ = select(_e258_, 0.00001f, (_e258_ < 0.00001f));
                        phi_420_ = select(_e261_, 0.495f, (_e261_ > 0.495f));
                    }
                    let _e265_ = phi_420_;
                    let _e266_ = (_e265_ <= 0.25f);
                    if _e266_ {
                        phi_426_ = _e265_;
                    } else {
                        phi_426_ = (0.5f - _e265_);
                    }
                    let _e269_ = phi_426_;
                    let _e270_ = (3.1415927f * _e269_);
                    let _e271_ = (_e270_ * _e270_);
                    let _e282_ = (_e270_ * (1f + (_e271_ * (-0.16666667f + (_e271_ * (0.008333334f + (_e271_ * (-0.0001984127f + (_e271_ * (0.0000027557319f + (_e271_ * -0.000000025052108f)))))))))));
                    let _e292_ = (1f + (_e271_ * (-0.5f + (_e271_ * (0.041666668f + (_e271_ * (-0.0013888889f + (_e271_ * (0.000024801588f + (_e271_ * -0.0000002755732f))))))))));
                    let _e294_ = select(_e282_, _e292_, _e266_);
                    if (_e294_ != _e294_) {
                        phi_7198_ = true;
                    } else {
                        phi_7198_ = (0.000001f >= _e294_);
                    }
                    let _e298_ = phi_7198_;
                    let _e299_ = select(_e294_, 0.000001f, _e298_);
                    let _e302_ = bitcast<f32>((2129859011u - bitcast<u32>(_e299_)));
                    let _e306_ = (_e302_ + (_e302_ * (1f - (_e299_ * _e302_))));
                    let _e310_ = (_e306_ + (_e306_ * (1f - (_e299_ * _e306_))));
                    let _e315_ = (select(_e292_, _e282_, _e266_) * (_e310_ + (_e310_ * (1f - (_e299_ * _e310_)))));
                    let _e316_ = bitcast<u32>(_e254_);
                    let _e317_ = (_e316_ & 2139095040u);
                    if (_e317_ != 2139095040u) {
                        let _e319_ = (_e317_ == 2139095040u);
                        if _e319_ {
                            if ((_e316_ & 2147483647u) > 2139095040u) {
                                phi_522_ = f32();
                                phi_523_ = true;
                            } else {
                                let _e334_ = ((_e316_ & 2147483648u) == 0u);
                                if _e334_ {
                                    phi_520_ = 64f;
                                } else {
                                    phi_520_ = f32();
                                }
                                let _e336_ = phi_520_;
                                phi_522_ = _e336_;
                                phi_523_ = select(true, false, _e334_);
                            }
                            let _e339_ = phi_522_;
                            let _e341_ = phi_523_;
                            if _e341_ {
                                phi_543_ = 0.05f;
                            } else {
                                phi_543_ = _e339_;
                            }
                            let _e343_ = phi_543_;
                            phi_602_ = _e343_;
                        } else {
                            if (_e254_ < 0.05f) {
                                phi_601_ = 0.05f;
                            } else {
                                if (_e254_ > 64f) {
                                    phi_600_ = 64f;
                                } else {
                                    if _e319_ {
                                        phi_594_ = true;
                                    } else {
                                        phi_594_ = (_e317_ == 0u);
                                    }
                                    let _e324_ = phi_594_;
                                    phi_600_ = bitcast<f32>(select(_e316_, 0u, _e324_));
                                }
                                let _e328_ = phi_600_;
                                phi_601_ = _e328_;
                            }
                            let _e330_ = phi_601_;
                            phi_602_ = _e330_;
                        }
                        let _e345_ = phi_602_;
                        phi_603_ = _e345_;
                    } else {
                        phi_603_ = 0.70710677f;
                    }
                    let _e347_ = phi_603_;
                    if ((bitcast<u32>(_e347_) & 2139095040u) != 2139095040u) {
                        let _e351_ = (_e347_ <= 0f);
                        if _e351_ {
                            phi_696_ = f32();
                        } else {
                            if (_e347_ < 0.00001f) {
                                let _e383_ = (select(0.000000000000000000000001f, _e347_, (_e347_ > 0.000000000000000000000001f)) * 18446744000000000000f);
                                if (_e383_ != _e383_) {
                                    phi_7273_ = true;
                                } else {
                                    phi_7273_ = (0.000001f >= _e383_);
                                }
                                let _e387_ = phi_7273_;
                                let _e388_ = select(_e383_, 0.000001f, _e387_);
                                let _e391_ = bitcast<f32>((2129859011u - bitcast<u32>(_e388_)));
                                let _e395_ = (_e391_ + (_e391_ * (1f - (_e388_ * _e391_))));
                                let _e399_ = (_e395_ + (_e395_ * (1f - (_e388_ * _e395_))));
                                let _e405_ = bitcast<u32>(((_e399_ + (_e399_ * (1f - (_e388_ * _e399_)))) * 18446744000000000000f));
                                let _e406_ = (_e405_ & 2139095040u);
                                if (_e406_ == 2139095040u) {
                                    phi_654_ = true;
                                } else {
                                    phi_654_ = (_e406_ == 0u);
                                }
                                let _e410_ = phi_654_;
                                phi_695_ = bitcast<f32>(select(_e405_, 0u, _e410_));
                            } else {
                                if (_e347_ != _e347_) {
                                    phi_7213_ = true;
                                } else {
                                    phi_7213_ = (0.000001f >= _e347_);
                                }
                                let _e356_ = phi_7213_;
                                let _e357_ = select(_e347_, 0.000001f, _e356_);
                                let _e360_ = bitcast<f32>((2129859011u - bitcast<u32>(_e357_)));
                                let _e364_ = (_e360_ + (_e360_ * (1f - (_e357_ * _e360_))));
                                let _e368_ = (_e364_ + (_e364_ * (1f - (_e357_ * _e364_))));
                                let _e373_ = bitcast<u32>((_e368_ + (_e368_ * (1f - (_e357_ * _e368_)))));
                                let _e374_ = (_e373_ & 2139095040u);
                                if (_e374_ == 2139095040u) {
                                    phi_689_ = true;
                                } else {
                                    phi_689_ = (_e374_ == 0u);
                                }
                                let _e378_ = phi_689_;
                                phi_695_ = bitcast<f32>(select(_e373_, 0u, _e378_));
                            }
                            let _e414_ = phi_695_;
                            phi_696_ = _e414_;
                        }
                        let _e416_ = phi_696_;
                        phi_697_ = _e416_;
                        phi_698_ = _e351_;
                    } else {
                        phi_697_ = f32();
                        phi_698_ = true;
                    }
                    let _e418_ = phi_697_;
                    let _e420_ = phi_698_;
                    let _e421_ = select(_e418_, 0f, _e420_);
                    let _e422_ = (_e234_ + 6u);
                    if _e235_ {
                        phi_714_ = 0u;
                    } else {
                        let _e423_ = (_e116_ - 1u);
                        phi_714_ = select(_e423_, _e422_, (_e422_ < _e423_));
                    }
                    let _e427_ = phi_714_;
                    if (_e427_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e431_ = seed_params.member[_e427_];
                    let _e432_ = bitcast<u32>(_e431_);
                    let _e433_ = (_e432_ & 2139095040u);
                    if (_e433_ == 2139095040u) {
                        phi_732_ = true;
                    } else {
                        phi_732_ = (_e433_ == 0u);
                    }
                    let _e437_ = phi_732_;
                    let _e439_ = bitcast<f32>(select(_e432_, 0u, _e437_));
                    let _e440_ = (_e234_ + 7u);
                    if _e235_ {
                        phi_749_ = 0u;
                    } else {
                        let _e441_ = (_e116_ - 1u);
                        phi_749_ = select(_e441_, _e440_, (_e440_ < _e441_));
                    }
                    let _e445_ = phi_749_;
                    if (_e445_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e449_ = seed_params.member[_e445_];
                    let _e450_ = bitcast<u32>(_e449_);
                    let _e451_ = (_e450_ & 2139095040u);
                    if (_e451_ == 2139095040u) {
                        phi_767_ = true;
                    } else {
                        phi_767_ = (_e451_ == 0u);
                    }
                    let _e455_ = phi_767_;
                    let _e457_ = bitcast<f32>(select(_e450_, 0u, _e455_));
                    let _e458_ = (_e234_ + 8u);
                    if _e235_ {
                        phi_784_ = 0u;
                    } else {
                        let _e459_ = (_e116_ - 1u);
                        phi_784_ = select(_e459_, _e458_, (_e458_ < _e459_));
                    }
                    let _e463_ = phi_784_;
                    if (_e463_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e467_ = seed_params.member[_e463_];
                    let _e468_ = bitcast<u32>(_e467_);
                    let _e469_ = (_e468_ & 2139095040u);
                    if (_e469_ == 2139095040u) {
                        phi_802_ = true;
                    } else {
                        phi_802_ = (_e469_ == 0u);
                    }
                    let _e473_ = phi_802_;
                    let _e475_ = bitcast<f32>(select(_e468_, 0u, _e473_));
                    let _e476_ = (_e234_ + 9u);
                    if _e235_ {
                        phi_819_ = 0u;
                    } else {
                        let _e477_ = (_e116_ - 1u);
                        phi_819_ = select(_e477_, _e476_, (_e476_ < _e477_));
                    }
                    let _e481_ = phi_819_;
                    if (_e481_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e485_ = seed_params.member[_e481_];
                    let _e486_ = bitcast<u32>(_e485_);
                    let _e487_ = (_e486_ & 2139095040u);
                    if (_e487_ == 2139095040u) {
                        phi_837_ = true;
                    } else {
                        phi_837_ = (_e487_ == 0u);
                    }
                    let _e491_ = phi_837_;
                    let _e493_ = bitcast<f32>(select(_e486_, 0u, _e491_));
                    let _e494_ = (_e234_ + 10u);
                    if _e235_ {
                        phi_854_ = 0u;
                    } else {
                        let _e495_ = (_e116_ - 1u);
                        phi_854_ = select(_e495_, _e494_, (_e494_ < _e495_));
                    }
                    let _e499_ = phi_854_;
                    if (_e499_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e503_ = seed_params.member[_e499_];
                    let _e504_ = bitcast<u32>(_e503_);
                    let _e505_ = (_e504_ & 2139095040u);
                    if (_e505_ == 2139095040u) {
                        phi_872_ = true;
                    } else {
                        phi_872_ = (_e505_ == 0u);
                    }
                    let _e509_ = phi_872_;
                    let _e511_ = bitcast<f32>(select(_e504_, 0u, _e509_));
                    let _e512_ = (_e234_ + 11u);
                    if _e235_ {
                        phi_889_ = 0u;
                    } else {
                        let _e513_ = (_e116_ - 1u);
                        phi_889_ = select(_e513_, _e512_, (_e512_ < _e513_));
                    }
                    let _e517_ = phi_889_;
                    if (_e517_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e521_ = seed_params.member[_e517_];
                    let _e522_ = bitcast<u32>(_e521_);
                    let _e523_ = (_e522_ & 2139095040u);
                    if (_e523_ == 2139095040u) {
                        phi_907_ = true;
                    } else {
                        phi_907_ = (_e523_ == 0u);
                    }
                    let _e527_ = phi_907_;
                    let _e529_ = bitcast<f32>(select(_e522_, 0u, _e527_));
                    let _e535_ = select(select(select(0f, 0.999995f, (0.999995f <= _e439_)), _e439_, (_e439_ <= 0.999995f)), 0f, (_e439_ <= 0f));
                    let _e541_ = select(select(select(0f, 1f, (1f <= _e457_)), _e457_, (_e457_ <= 1f)), 0f, (_e457_ <= 0f));
                    let _e553_ = select(select(select(0f, 64f, (64f <= _e493_)), _e493_, (_e493_ <= 64f)), 0f, (_e493_ <= 0f));
                    let _e559_ = select(select(select(0f, 1f, (1f <= _e511_)), _e511_, (_e511_ <= 1f)), 0f, (_e511_ <= 0f));
                    let _e565_ = select(select(select(0f, 1f, (1f <= _e529_)), _e529_, (_e529_ <= 1f)), 0f, (_e529_ <= 0f));
                    if (_e421_ != _e421_) {
                        phi_7333_ = true;
                    } else {
                        phi_7333_ = (0f >= _e421_);
                    }
                    let _e569_ = phi_7333_;
                    let _e570_ = select(_e421_, 0f, _e569_);
                    if (_e315_ != _e315_) {
                        phi_7393_ = true;
                    } else {
                        phi_7393_ = (0.00001f >= _e315_);
                    }
                    let _e574_ = phi_7393_;
                    let _e575_ = select(_e315_, 0.00001f, _e574_);
                    if (_e570_ != _e570_) {
                        phi_7453_ = true;
                    } else {
                        phi_7453_ = (0f >= _e570_);
                    }
                    let _e579_ = phi_7453_;
                    let _e583_ = (1f + (_e575_ * (_e575_ + select(_e570_, 0f, _e579_))));
                    let _e586_ = bitcast<f32>((2129859011u - bitcast<u32>(_e583_)));
                    let _e590_ = (_e586_ + (_e586_ * (1f - (_e583_ * _e586_))));
                    let _e594_ = (_e590_ + (_e590_ * (1f - (_e583_ * _e590_))));
                    let _e595_ = (_e575_ * _e594_);
                    let _e596_ = (_e575_ * _e595_);
                    let _e597_ = (_e315_ + _e315_);
                    let _e598_ = bitcast<u32>(_e597_);
                    let _e599_ = (_e598_ & 2139095040u);
                    let _e600_ = (_e599_ == 2139095040u);
                    if _e600_ {
                        if ((_e598_ & 2147483647u) > 2139095040u) {
                            phi_1426_ = f32();
                            phi_1427_ = true;
                        } else {
                            let _e615_ = ((_e598_ & 2147483648u) == 0u);
                            if _e615_ {
                                phi_1424_ = 128f;
                            } else {
                                phi_1424_ = f32();
                            }
                            let _e617_ = phi_1424_;
                            phi_1426_ = _e617_;
                            phi_1427_ = select(true, false, _e615_);
                        }
                        let _e620_ = phi_1426_;
                        let _e622_ = phi_1427_;
                        phi_1506_ = select(_e620_, 0f, _e622_);
                    } else {
                        if (_e597_ < 0f) {
                            phi_1505_ = 0f;
                        } else {
                            if (_e597_ > 128f) {
                                phi_1504_ = 128f;
                            } else {
                                if _e600_ {
                                    phi_1498_ = true;
                                } else {
                                    phi_1498_ = (_e599_ == 0u);
                                }
                                let _e605_ = phi_1498_;
                                phi_1504_ = bitcast<f32>(select(_e598_, 0u, _e605_));
                            }
                            let _e609_ = phi_1504_;
                            phi_1505_ = _e609_;
                        }
                        let _e611_ = phi_1505_;
                        phi_1506_ = _e611_;
                    }
                    let _e625_ = phi_1506_;
                    let _e626_ = (_e234_ + 2u);
                    if _e235_ {
                        phi_1518_ = 0u;
                    } else {
                        let _e627_ = (_e116_ - 1u);
                        phi_1518_ = select(_e627_, _e626_, (_e626_ < _e627_));
                    }
                    let _e631_ = phi_1518_;
                    if (_e631_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e635_ = seed_params.member[_e631_];
                    let _e636_ = bitcast<u32>(_e635_);
                    let _e637_ = (_e636_ & 2139095040u);
                    if (_e637_ == 2139095040u) {
                        phi_1536_ = true;
                    } else {
                        phi_1536_ = (_e637_ == 0u);
                    }
                    let _e641_ = phi_1536_;
                    let _e643_ = bitcast<f32>(select(_e636_, 0u, _e641_));
                    let _e644_ = (_e234_ + 3u);
                    if _e235_ {
                        phi_1553_ = 0u;
                    } else {
                        let _e645_ = (_e116_ - 1u);
                        phi_1553_ = select(_e645_, _e644_, (_e644_ < _e645_));
                    }
                    let _e649_ = phi_1553_;
                    if (_e649_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e653_ = seed_params.member[_e649_];
                    let _e654_ = bitcast<u32>(_e653_);
                    let _e655_ = (_e654_ & 2139095040u);
                    if (_e655_ == 2139095040u) {
                        phi_1571_ = true;
                    } else {
                        phi_1571_ = (_e655_ == 0u);
                    }
                    let _e659_ = phi_1571_;
                    let _e661_ = bitcast<f32>(select(_e654_, 0u, _e659_));
                    let _e662_ = (_e234_ + 4u);
                    if _e235_ {
                        phi_1588_ = 0u;
                    } else {
                        let _e663_ = (_e116_ - 1u);
                        phi_1588_ = select(_e663_, _e662_, (_e662_ < _e663_));
                    }
                    let _e667_ = phi_1588_;
                    if (_e667_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e671_ = seed_params.member[_e667_];
                    let _e672_ = bitcast<u32>(_e671_);
                    let _e673_ = (_e672_ & 2139095040u);
                    if (_e673_ == 2139095040u) {
                        phi_1606_ = true;
                    } else {
                        phi_1606_ = (_e673_ == 0u);
                    }
                    let _e677_ = phi_1606_;
                    let _e679_ = bitcast<f32>(select(_e672_, 0u, _e677_));
                    let _e680_ = (_e234_ + 5u);
                    if _e235_ {
                        phi_1623_ = 0u;
                    } else {
                        let _e681_ = (_e116_ - 1u);
                        phi_1623_ = select(_e681_, _e680_, (_e680_ < _e681_));
                    }
                    let _e685_ = phi_1623_;
                    if (_e685_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e689_ = seed_params.member[_e685_];
                    let _e690_ = bitcast<u32>(_e689_);
                    let _e691_ = (_e690_ & 2139095040u);
                    if (_e691_ == 2139095040u) {
                        phi_1641_ = true;
                    } else {
                        phi_1641_ = (_e691_ == 0u);
                    }
                    let _e695_ = phi_1641_;
                    let _e697_ = bitcast<f32>(select(_e690_, 0u, _e695_));
                    let _e698_ = (_e234_ + 12u);
                    if _e235_ {
                        phi_1658_ = 0u;
                    } else {
                        let _e699_ = (_e116_ - 1u);
                        phi_1658_ = select(_e699_, _e698_, (_e698_ < _e699_));
                    }
                    let _e703_ = phi_1658_;
                    if (_e703_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e707_ = seed_params.member[_e703_];
                    let _e708_ = bitcast<u32>(_e707_);
                    let _e709_ = (_e708_ & 2139095040u);
                    let _e710_ = (_e709_ == 2139095040u);
                    if _e710_ {
                        if ((_e708_ & 2147483647u) > 2139095040u) {
                            phi_1710_ = f32();
                            phi_1711_ = true;
                        } else {
                            let _e725_ = ((_e708_ & 2147483648u) == 0u);
                            if _e725_ {
                                phi_1708_ = 1f;
                            } else {
                                phi_1708_ = f32();
                            }
                            let _e727_ = phi_1708_;
                            phi_1710_ = _e727_;
                            phi_1711_ = select(true, false, _e725_);
                        }
                        let _e730_ = phi_1710_;
                        let _e732_ = phi_1711_;
                        if _e732_ {
                            phi_1731_ = -1f;
                        } else {
                            phi_1731_ = _e730_;
                        }
                        let _e734_ = phi_1731_;
                        phi_1790_ = _e734_;
                    } else {
                        if (_e707_ < -1f) {
                            phi_1789_ = -1f;
                        } else {
                            if (_e707_ > 1f) {
                                phi_1788_ = 1f;
                            } else {
                                if _e710_ {
                                    phi_1782_ = true;
                                } else {
                                    phi_1782_ = (_e709_ == 0u);
                                }
                                let _e715_ = phi_1782_;
                                phi_1788_ = bitcast<f32>(select(_e708_, 0u, _e715_));
                            }
                            let _e719_ = phi_1788_;
                            phi_1789_ = _e719_;
                        }
                        let _e721_ = phi_1789_;
                        phi_1790_ = _e721_;
                    }
                    let _e736_ = phi_1790_;
                    let _e737_ = (_e234_ + 13u);
                    if _e235_ {
                        phi_1802_ = 0u;
                    } else {
                        let _e738_ = (_e116_ - 1u);
                        phi_1802_ = select(_e738_, _e737_, (_e737_ < _e738_));
                    }
                    let _e742_ = phi_1802_;
                    if (_e742_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e746_ = seed_params.member[_e742_];
                    let _e747_ = bitcast<u32>(_e746_);
                    let _e748_ = (_e747_ & 2139095040u);
                    let _e749_ = (_e748_ == 2139095040u);
                    if _e749_ {
                        if ((_e747_ & 2147483647u) > 2139095040u) {
                            phi_1854_ = f32();
                            phi_1855_ = true;
                        } else {
                            let _e764_ = ((_e747_ & 2147483648u) == 0u);
                            if _e764_ {
                                phi_1852_ = 4f;
                            } else {
                                phi_1852_ = f32();
                            }
                            let _e766_ = phi_1852_;
                            phi_1854_ = _e766_;
                            phi_1855_ = select(true, false, _e764_);
                        }
                        let _e769_ = phi_1854_;
                        let _e771_ = phi_1855_;
                        if _e771_ {
                            phi_1875_ = -4f;
                        } else {
                            phi_1875_ = _e769_;
                        }
                        let _e773_ = phi_1875_;
                        phi_1934_ = _e773_;
                    } else {
                        if (_e746_ < -4f) {
                            phi_1933_ = -4f;
                        } else {
                            if (_e746_ > 4f) {
                                phi_1932_ = 4f;
                            } else {
                                if _e749_ {
                                    phi_1926_ = true;
                                } else {
                                    phi_1926_ = (_e748_ == 0u);
                                }
                                let _e754_ = phi_1926_;
                                phi_1932_ = bitcast<f32>(select(_e747_, 0u, _e754_));
                            }
                            let _e758_ = phi_1932_;
                            phi_1933_ = _e758_;
                        }
                        let _e760_ = phi_1933_;
                        phi_1934_ = _e760_;
                    }
                    let _e775_ = phi_1934_;
                    let _e776_ = (_e234_ + 14u);
                    if _e235_ {
                        phi_1946_ = 0u;
                    } else {
                        let _e777_ = (_e116_ - 1u);
                        phi_1946_ = select(_e777_, _e776_, (_e776_ < _e777_));
                    }
                    let _e781_ = phi_1946_;
                    if (_e781_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e785_ = seed_params.member[_e781_];
                    let _e786_ = bitcast<u32>(_e785_);
                    let _e787_ = (_e786_ & 2139095040u);
                    let _e788_ = (_e787_ == 2139095040u);
                    if _e788_ {
                        if ((_e786_ & 2147483647u) > 2139095040u) {
                            phi_1998_ = f32();
                            phi_1999_ = true;
                        } else {
                            let _e803_ = ((_e786_ & 2147483648u) == 0u);
                            if _e803_ {
                                phi_1996_ = 64f;
                            } else {
                                phi_1996_ = f32();
                            }
                            let _e805_ = phi_1996_;
                            phi_1998_ = _e805_;
                            phi_1999_ = select(true, false, _e803_);
                        }
                        let _e808_ = phi_1998_;
                        let _e810_ = phi_1999_;
                        if _e810_ {
                            phi_2019_ = -64f;
                        } else {
                            phi_2019_ = _e808_;
                        }
                        let _e812_ = phi_2019_;
                        phi_2078_ = _e812_;
                    } else {
                        if (_e785_ < -64f) {
                            phi_2077_ = -64f;
                        } else {
                            if (_e785_ > 64f) {
                                phi_2076_ = 64f;
                            } else {
                                if _e788_ {
                                    phi_2070_ = true;
                                } else {
                                    phi_2070_ = (_e787_ == 0u);
                                }
                                let _e793_ = phi_2070_;
                                phi_2076_ = bitcast<f32>(select(_e786_, 0u, _e793_));
                            }
                            let _e797_ = phi_2076_;
                            phi_2077_ = _e797_;
                        }
                        let _e799_ = phi_2077_;
                        phi_2078_ = _e799_;
                    }
                    let _e814_ = phi_2078_;
                    let _e815_ = (_e234_ + 15u);
                    if _e235_ {
                        phi_2090_ = 0u;
                    } else {
                        let _e816_ = (_e116_ - 1u);
                        phi_2090_ = select(_e816_, _e815_, (_e815_ < _e816_));
                    }
                    let _e820_ = phi_2090_;
                    if (_e820_ < _e116_) {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e824_ = seed_params.member[_e820_];
                    let _e825_ = bitcast<u32>(_e824_);
                    let _e826_ = (_e825_ & 2139095040u);
                    let _e827_ = (_e826_ == 2139095040u);
                    if _e827_ {
                        if ((_e825_ & 2147483647u) > 2139095040u) {
                            phi_2142_ = f32();
                            phi_2143_ = true;
                        } else {
                            let _e842_ = ((_e825_ & 2147483648u) == 0u);
                            if _e842_ {
                                phi_2140_ = 64f;
                            } else {
                                phi_2140_ = f32();
                            }
                            let _e844_ = phi_2140_;
                            phi_2142_ = _e844_;
                            phi_2143_ = select(true, false, _e842_);
                        }
                        let _e847_ = phi_2142_;
                        let _e849_ = phi_2143_;
                        if _e849_ {
                            phi_2163_ = -64f;
                        } else {
                            phi_2163_ = _e847_;
                        }
                        let _e851_ = phi_2163_;
                        phi_2222_ = _e851_;
                    } else {
                        if (_e824_ < -64f) {
                            phi_2221_ = -64f;
                        } else {
                            if (_e824_ > 64f) {
                                phi_2220_ = 64f;
                            } else {
                                if _e827_ {
                                    phi_2214_ = true;
                                } else {
                                    phi_2214_ = (_e826_ == 0u);
                                }
                                let _e832_ = phi_2214_;
                                phi_2220_ = bitcast<f32>(select(_e825_, 0u, _e832_));
                            }
                            let _e836_ = phi_2220_;
                            phi_2221_ = _e836_;
                        }
                        let _e838_ = phi_2221_;
                        phi_2222_ = _e838_;
                    }
                    let _e853_ = phi_2222_;
                    if _e155_ {
                        let _e855_ = (_e595_ + _e595_);
                        let _e856_ = (_e596_ + _e596_);
                        phi_2244_ = type_22_(((_e594_ + _e594_) - 1f), -(_e855_), _e855_, (1f - _e856_), (_e855_ * _e191_.x), (_e856_ * _e191_.x));
                    } else {
                        phi_2244_ = type_22_(1f, 0f, 0f, 1f, 0f, 0f);
                    }
                    let _e865_ = phi_2244_;
                    let _e867_ = select(255u, _e110_, (_e110_ < 255u));
                    let _e869_ = (_e867_ < 1536u);
                    if _e869_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e867_] = _e865_.member;
                    let _e872_ = (256u + _e867_);
                    let _e873_ = (_e872_ < 1536u);
                    if _e873_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e872_] = _e865_.member_1_;
                    let _e876_ = (512u + _e867_);
                    let _e877_ = (_e876_ < 1536u);
                    if _e877_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e876_] = _e865_.member_2_;
                    let _e880_ = (768u + _e867_);
                    let _e881_ = (_e880_ < 1536u);
                    if _e881_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e880_] = _e865_.member_3_;
                    let _e884_ = (1024u + _e867_);
                    let _e885_ = (_e884_ < 1536u);
                    if _e885_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e884_] = _e865_.member_4_;
                    let _e888_ = (1280u + _e867_);
                    let _e889_ = (_e888_ < 1536u);
                    if _e889_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e888_] = _e865_.member_5_;
                    workgroupBarrier();
                    phi_2304_ = 1u;
                    loop {
                        let _e892_ = phi_2304_;
                        let _e893_ = (_e892_ < 256u);
                        if _e893_ {
                            let _e895_ = (_e892_ << bitcast<u32>(1i));
                            let _e898_ = (((_e110_ + 1u) * _e895_) - 1u);
                            if (_e898_ < 256u) {
                                let _e900_ = (_e898_ - _e892_);
                                let _e902_ = select(255u, _e900_, (_e900_ < 255u));
                                if (_e902_ < 1536u) {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e905_ = scan_scratch[_e902_];
                                let _e906_ = (256u + _e902_);
                                if (_e906_ < 1536u) {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e909_ = scan_scratch[_e906_];
                                let _e910_ = (512u + _e902_);
                                if (_e910_ < 1536u) {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e913_ = scan_scratch[_e910_];
                                let _e914_ = (768u + _e902_);
                                if (_e914_ < 1536u) {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e917_ = scan_scratch[_e914_];
                                let _e918_ = (1024u + _e902_);
                                if (_e918_ < 1536u) {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e921_ = scan_scratch[_e918_];
                                let _e922_ = (1280u + _e902_);
                                if (_e922_ < 1536u) {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e925_ = scan_scratch[_e922_];
                                let _e927_ = select(255u, _e898_, (_e898_ < 255u));
                                let _e928_ = (_e927_ < 1536u);
                                if _e928_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e930_ = scan_scratch[_e927_];
                                let _e931_ = (256u + _e927_);
                                let _e932_ = (_e931_ < 1536u);
                                if _e932_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e934_ = scan_scratch[_e931_];
                                let _e935_ = (512u + _e927_);
                                let _e936_ = (_e935_ < 1536u);
                                if _e936_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e938_ = scan_scratch[_e935_];
                                let _e939_ = (768u + _e927_);
                                let _e940_ = (_e939_ < 1536u);
                                if _e940_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e942_ = scan_scratch[_e939_];
                                let _e943_ = (1024u + _e927_);
                                let _e944_ = (_e943_ < 1536u);
                                if _e944_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e946_ = scan_scratch[_e943_];
                                let _e947_ = (1280u + _e927_);
                                let _e948_ = (_e947_ < 1536u);
                                if _e948_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                let _e950_ = scan_scratch[_e947_];
                                if _e928_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                scan_scratch[_e927_] = ((_e930_ * _e905_) + (_e934_ * _e913_));
                                if _e932_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                scan_scratch[_e931_] = ((_e930_ * _e909_) + (_e934_ * _e917_));
                                if _e936_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                scan_scratch[_e935_] = ((_e938_ * _e905_) + (_e942_ * _e913_));
                                if _e940_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                scan_scratch[_e939_] = ((_e938_ * _e909_) + (_e942_ * _e917_));
                                if _e944_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                scan_scratch[_e943_] = (((_e930_ * _e921_) + (_e934_ * _e925_)) + _e946_);
                                if _e948_ {
                                } else {
                                    phi_9933_ = true;
                                    break;
                                }
                                scan_scratch[_e947_] = (((_e938_ * _e921_) + (_e942_ * _e925_)) + _e950_);
                            }
                            workgroupBarrier();
                            phi_2305_ = _e895_;
                        } else {
                            phi_2305_ = u32();
                        }
                        let _e972_ = phi_2305_;
                        phi_2304_ = _e972_;
                        phi_9933_ = _e194_;
                        if !(_e893_) {
                            break;
                        }
                    }
                    let _e975_ = phi_9933_;
                    phi_10497_ = _e975_;
                    if _e975_ {
                        break;
                    }
                    let _e976_ = (_e110_ == 255u);
                    if _e976_ {
                        scan_scratch[255] = 1f;
                        scan_scratch[511] = 0f;
                        scan_scratch[767] = 0f;
                        scan_scratch[1023] = 1f;
                        scan_scratch[1279] = 0f;
                        scan_scratch[1535] = 0f;
                    }
                    workgroupBarrier();
                    phi_2567_ = 128u;
                    loop {
                        let _e984_ = phi_2567_;
                        let _e985_ = (_e984_ > 0u);
                        if _e985_ {
                            let _e990_ = (((_e110_ + 1u) * (_e984_ << bitcast<u32>(1i))) - 1u);
                            if (_e990_ < 256u) {
                                let _e992_ = (_e990_ - _e984_);
                                let _e994_ = select(255u, _e992_, (_e992_ < 255u));
                                let _e995_ = (_e994_ < 1536u);
                                if _e995_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e997_ = scan_scratch[_e994_];
                                let _e998_ = (256u + _e994_);
                                let _e999_ = (_e998_ < 1536u);
                                if _e999_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1001_ = scan_scratch[_e998_];
                                let _e1002_ = (512u + _e994_);
                                let _e1003_ = (_e1002_ < 1536u);
                                if _e1003_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1005_ = scan_scratch[_e1002_];
                                let _e1006_ = (768u + _e994_);
                                let _e1007_ = (_e1006_ < 1536u);
                                if _e1007_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1009_ = scan_scratch[_e1006_];
                                let _e1010_ = (1024u + _e994_);
                                let _e1011_ = (_e1010_ < 1536u);
                                if _e1011_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1013_ = scan_scratch[_e1010_];
                                let _e1014_ = (1280u + _e994_);
                                let _e1015_ = (_e1014_ < 1536u);
                                if _e1015_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1017_ = scan_scratch[_e1014_];
                                let _e1019_ = select(255u, _e990_, (_e990_ < 255u));
                                let _e1020_ = (_e1019_ < 1536u);
                                if _e1020_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1022_ = scan_scratch[_e1019_];
                                let _e1023_ = (256u + _e1019_);
                                let _e1024_ = (_e1023_ < 1536u);
                                if _e1024_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1026_ = scan_scratch[_e1023_];
                                let _e1027_ = (512u + _e1019_);
                                let _e1028_ = (_e1027_ < 1536u);
                                if _e1028_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1030_ = scan_scratch[_e1027_];
                                let _e1031_ = (768u + _e1019_);
                                let _e1032_ = (_e1031_ < 1536u);
                                if _e1032_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1034_ = scan_scratch[_e1031_];
                                let _e1035_ = (1024u + _e1019_);
                                let _e1036_ = (_e1035_ < 1536u);
                                if _e1036_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1038_ = scan_scratch[_e1035_];
                                let _e1039_ = (1280u + _e1019_);
                                let _e1040_ = (_e1039_ < 1536u);
                                if _e1040_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                let _e1042_ = scan_scratch[_e1039_];
                                if _e995_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e994_] = _e1022_;
                                if _e999_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e998_] = _e1026_;
                                if _e1003_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1002_] = _e1030_;
                                if _e1007_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1006_] = _e1034_;
                                if _e1011_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1010_] = _e1038_;
                                if _e1015_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1014_] = _e1042_;
                                if _e1020_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1019_] = ((_e997_ * _e1022_) + (_e1001_ * _e1030_));
                                if _e1024_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1023_] = ((_e997_ * _e1026_) + (_e1001_ * _e1034_));
                                if _e1028_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1027_] = ((_e1005_ * _e1022_) + (_e1009_ * _e1030_));
                                if _e1032_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1031_] = ((_e1005_ * _e1026_) + (_e1009_ * _e1034_));
                                if _e1036_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1035_] = (((_e997_ * _e1038_) + (_e1001_ * _e1042_)) + _e1013_);
                                if _e1040_ {
                                } else {
                                    phi_10242_ = true;
                                    break;
                                }
                                scan_scratch[_e1039_] = (((_e1005_ * _e1038_) + (_e1009_ * _e1042_)) + _e1017_);
                            }
                            workgroupBarrier();
                            phi_2568_ = (_e984_ >> bitcast<u32>(1i));
                        } else {
                            phi_2568_ = u32();
                        }
                        let _e1066_ = phi_2568_;
                        phi_2567_ = _e1066_;
                        phi_10242_ = _e975_;
                        if !(_e985_) {
                            break;
                        }
                    }
                    let _e1069_ = phi_10242_;
                    phi_10497_ = _e1069_;
                    if _e1069_ {
                        break;
                    }
                    if _e869_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    if _e873_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    if _e877_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    if _e881_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    if _e885_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e1070_ = scan_scratch[_e884_];
                    if _e889_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e1071_ = scan_scratch[_e888_];
                    workgroupBarrier();
                    if _e155_ {
                        let _e1072_ = (_e191_.x - _e1071_);
                        let _e1075_ = ((_e594_ * _e1070_) + (_e595_ * _e1072_));
                        let _e1079_ = ((_e1071_ + (_e595_ * _e1070_)) + (_e596_ * _e1072_));
                        let _e1090_ = bitcast<u32>(((((_e643_ * _e1079_) + (_e661_ * _e1075_)) + (_e679_ * ((_e191_.x - (_e570_ * _e1075_)) - _e1079_))) + (_e697_ * _e191_.x)));
                        let _e1091_ = (_e1090_ & 2139095040u);
                        if (_e1091_ == 2139095040u) {
                            phi_3110_ = true;
                        } else {
                            phi_3110_ = (_e1091_ == 0u);
                        }
                        let _e1095_ = phi_3110_;
                        let _e1098_ = bitcast<u32>(_e1075_);
                        let _e1099_ = (_e1098_ & 2139095040u);
                        if (_e1099_ == 2139095040u) {
                            phi_3126_ = true;
                        } else {
                            phi_3126_ = (_e1099_ == 0u);
                        }
                        let _e1103_ = phi_3126_;
                        phi_3134_ = type_21_(bitcast<f32>(select(_e1090_, 0u, _e1095_)), bitcast<f32>(select(_e1098_, 0u, _e1103_)));
                    } else {
                        phi_3134_ = type_21_(0f, 0f);
                    }
                    let _e1108_ = phi_3134_;
                    if _e155_ {
                        let _e1112_ = (_e595_ + _e595_);
                        let _e1113_ = (_e596_ + _e596_);
                        phi_3157_ = type_22_(((_e594_ + _e594_) - 1f), -(_e1112_), _e1112_, (1f - _e1113_), (_e1112_ * _e191_.y), (_e1113_ * _e191_.y));
                    } else {
                        phi_3157_ = type_22_(1f, 0f, 0f, 1f, 0f, 0f);
                    }
                    let _e1122_ = phi_3157_;
                    if _e869_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e867_] = _e1122_.member;
                    if _e873_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e872_] = _e1122_.member_1_;
                    if _e877_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e876_] = _e1122_.member_2_;
                    if _e881_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e880_] = _e1122_.member_3_;
                    if _e885_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e884_] = _e1122_.member_4_;
                    if _e889_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e888_] = _e1122_.member_5_;
                    workgroupBarrier();
                    phi_3217_ = 1u;
                    loop {
                        let _e1130_ = phi_3217_;
                        let _e1131_ = (_e1130_ < 256u);
                        if _e1131_ {
                            let _e1133_ = (_e1130_ << bitcast<u32>(1i));
                            let _e1136_ = (((_e110_ + 1u) * _e1133_) - 1u);
                            if (_e1136_ < 256u) {
                                let _e1138_ = (_e1136_ - _e1130_);
                                let _e1140_ = select(255u, _e1138_, (_e1138_ < 255u));
                                if (_e1140_ < 1536u) {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1143_ = scan_scratch[_e1140_];
                                let _e1144_ = (256u + _e1140_);
                                if (_e1144_ < 1536u) {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1147_ = scan_scratch[_e1144_];
                                let _e1148_ = (512u + _e1140_);
                                if (_e1148_ < 1536u) {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1151_ = scan_scratch[_e1148_];
                                let _e1152_ = (768u + _e1140_);
                                if (_e1152_ < 1536u) {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1155_ = scan_scratch[_e1152_];
                                let _e1156_ = (1024u + _e1140_);
                                if (_e1156_ < 1536u) {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1159_ = scan_scratch[_e1156_];
                                let _e1160_ = (1280u + _e1140_);
                                if (_e1160_ < 1536u) {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1163_ = scan_scratch[_e1160_];
                                let _e1165_ = select(255u, _e1136_, (_e1136_ < 255u));
                                let _e1166_ = (_e1165_ < 1536u);
                                if _e1166_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1168_ = scan_scratch[_e1165_];
                                let _e1169_ = (256u + _e1165_);
                                let _e1170_ = (_e1169_ < 1536u);
                                if _e1170_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1172_ = scan_scratch[_e1169_];
                                let _e1173_ = (512u + _e1165_);
                                let _e1174_ = (_e1173_ < 1536u);
                                if _e1174_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1176_ = scan_scratch[_e1173_];
                                let _e1177_ = (768u + _e1165_);
                                let _e1178_ = (_e1177_ < 1536u);
                                if _e1178_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1180_ = scan_scratch[_e1177_];
                                let _e1181_ = (1024u + _e1165_);
                                let _e1182_ = (_e1181_ < 1536u);
                                if _e1182_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1184_ = scan_scratch[_e1181_];
                                let _e1185_ = (1280u + _e1165_);
                                let _e1186_ = (_e1185_ < 1536u);
                                if _e1186_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                let _e1188_ = scan_scratch[_e1185_];
                                if _e1166_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                scan_scratch[_e1165_] = ((_e1168_ * _e1143_) + (_e1172_ * _e1151_));
                                if _e1170_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                scan_scratch[_e1169_] = ((_e1168_ * _e1147_) + (_e1172_ * _e1155_));
                                if _e1174_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                scan_scratch[_e1173_] = ((_e1176_ * _e1143_) + (_e1180_ * _e1151_));
                                if _e1178_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                scan_scratch[_e1177_] = ((_e1176_ * _e1147_) + (_e1180_ * _e1155_));
                                if _e1182_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                scan_scratch[_e1181_] = (((_e1168_ * _e1159_) + (_e1172_ * _e1163_)) + _e1184_);
                                if _e1186_ {
                                } else {
                                    phi_10257_ = true;
                                    break;
                                }
                                scan_scratch[_e1185_] = (((_e1176_ * _e1159_) + (_e1180_ * _e1163_)) + _e1188_);
                            }
                            workgroupBarrier();
                            phi_3218_ = _e1133_;
                        } else {
                            phi_3218_ = u32();
                        }
                        let _e1210_ = phi_3218_;
                        phi_3217_ = _e1210_;
                        phi_10257_ = _e1069_;
                        if !(_e1131_) {
                            break;
                        }
                    }
                    let _e1213_ = phi_10257_;
                    phi_10497_ = _e1213_;
                    if _e1213_ {
                        break;
                    }
                    if _e976_ {
                        scan_scratch[255] = 1f;
                        scan_scratch[511] = 0f;
                        scan_scratch[767] = 0f;
                        scan_scratch[1023] = 1f;
                        scan_scratch[1279] = 0f;
                        scan_scratch[1535] = 0f;
                    }
                    workgroupBarrier();
                    phi_3480_ = 128u;
                    loop {
                        let _e1221_ = phi_3480_;
                        let _e1222_ = (_e1221_ > 0u);
                        if _e1222_ {
                            let _e1227_ = (((_e110_ + 1u) * (_e1221_ << bitcast<u32>(1i))) - 1u);
                            if (_e1227_ < 256u) {
                                let _e1229_ = (_e1227_ - _e1221_);
                                let _e1231_ = select(255u, _e1229_, (_e1229_ < 255u));
                                let _e1232_ = (_e1231_ < 1536u);
                                if _e1232_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1234_ = scan_scratch[_e1231_];
                                let _e1235_ = (256u + _e1231_);
                                let _e1236_ = (_e1235_ < 1536u);
                                if _e1236_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1238_ = scan_scratch[_e1235_];
                                let _e1239_ = (512u + _e1231_);
                                let _e1240_ = (_e1239_ < 1536u);
                                if _e1240_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1242_ = scan_scratch[_e1239_];
                                let _e1243_ = (768u + _e1231_);
                                let _e1244_ = (_e1243_ < 1536u);
                                if _e1244_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1246_ = scan_scratch[_e1243_];
                                let _e1247_ = (1024u + _e1231_);
                                let _e1248_ = (_e1247_ < 1536u);
                                if _e1248_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1250_ = scan_scratch[_e1247_];
                                let _e1251_ = (1280u + _e1231_);
                                let _e1252_ = (_e1251_ < 1536u);
                                if _e1252_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1254_ = scan_scratch[_e1251_];
                                let _e1256_ = select(255u, _e1227_, (_e1227_ < 255u));
                                let _e1257_ = (_e1256_ < 1536u);
                                if _e1257_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1259_ = scan_scratch[_e1256_];
                                let _e1260_ = (256u + _e1256_);
                                let _e1261_ = (_e1260_ < 1536u);
                                if _e1261_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1263_ = scan_scratch[_e1260_];
                                let _e1264_ = (512u + _e1256_);
                                let _e1265_ = (_e1264_ < 1536u);
                                if _e1265_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1267_ = scan_scratch[_e1264_];
                                let _e1268_ = (768u + _e1256_);
                                let _e1269_ = (_e1268_ < 1536u);
                                if _e1269_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1271_ = scan_scratch[_e1268_];
                                let _e1272_ = (1024u + _e1256_);
                                let _e1273_ = (_e1272_ < 1536u);
                                if _e1273_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1275_ = scan_scratch[_e1272_];
                                let _e1276_ = (1280u + _e1256_);
                                let _e1277_ = (_e1276_ < 1536u);
                                if _e1277_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                let _e1279_ = scan_scratch[_e1276_];
                                if _e1232_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1231_] = _e1259_;
                                if _e1236_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1235_] = _e1263_;
                                if _e1240_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1239_] = _e1267_;
                                if _e1244_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1243_] = _e1271_;
                                if _e1248_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1247_] = _e1275_;
                                if _e1252_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1251_] = _e1279_;
                                if _e1257_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1256_] = ((_e1234_ * _e1259_) + (_e1238_ * _e1267_));
                                if _e1261_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1260_] = ((_e1234_ * _e1263_) + (_e1238_ * _e1271_));
                                if _e1265_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1264_] = ((_e1242_ * _e1259_) + (_e1246_ * _e1267_));
                                if _e1269_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1268_] = ((_e1242_ * _e1263_) + (_e1246_ * _e1271_));
                                if _e1273_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1272_] = (((_e1234_ * _e1275_) + (_e1238_ * _e1279_)) + _e1250_);
                                if _e1277_ {
                                } else {
                                    phi_10277_ = true;
                                    break;
                                }
                                scan_scratch[_e1276_] = (((_e1242_ * _e1275_) + (_e1246_ * _e1279_)) + _e1254_);
                            }
                            workgroupBarrier();
                            phi_3481_ = (_e1221_ >> bitcast<u32>(1i));
                        } else {
                            phi_3481_ = u32();
                        }
                        let _e1303_ = phi_3481_;
                        phi_3480_ = _e1303_;
                        phi_10277_ = _e1213_;
                        if !(_e1222_) {
                            break;
                        }
                    }
                    let _e1306_ = phi_10277_;
                    phi_10497_ = _e1306_;
                    if _e1306_ {
                        break;
                    }
                    if _e869_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    if _e873_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    if _e877_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    if _e881_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    if _e885_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e1307_ = scan_scratch[_e884_];
                    if _e889_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    let _e1308_ = scan_scratch[_e888_];
                    workgroupBarrier();
                    if _e155_ {
                        let _e1309_ = (_e191_.y - _e1308_);
                        let _e1312_ = ((_e594_ * _e1307_) + (_e595_ * _e1309_));
                        let _e1316_ = ((_e1308_ + (_e595_ * _e1307_)) + (_e596_ * _e1309_));
                        let _e1327_ = bitcast<u32>(((((_e643_ * _e1316_) + (_e661_ * _e1312_)) + (_e679_ * ((_e191_.y - (_e570_ * _e1312_)) - _e1316_))) + (_e697_ * _e191_.y)));
                        let _e1328_ = (_e1327_ & 2139095040u);
                        if (_e1328_ == 2139095040u) {
                            phi_4023_ = true;
                        } else {
                            phi_4023_ = (_e1328_ == 0u);
                        }
                        let _e1332_ = phi_4023_;
                        let _e1335_ = bitcast<u32>(_e1312_);
                        let _e1336_ = (_e1335_ & 2139095040u);
                        if (_e1336_ == 2139095040u) {
                            phi_4039_ = true;
                        } else {
                            phi_4039_ = (_e1336_ == 0u);
                        }
                        let _e1340_ = phi_4039_;
                        phi_4047_ = type_21_(bitcast<f32>(select(_e1327_, 0u, _e1332_)), bitcast<f32>(select(_e1335_, 0u, _e1340_)));
                    } else {
                        phi_4047_ = type_21_(0f, 0f);
                    }
                    let _e1345_ = phi_4047_;
                    if _e869_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e867_] = _e1108_.member;
                    if _e873_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e872_] = _e1345_.member;
                    if _e877_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e876_] = _e1108_.member_1_;
                    if _e881_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e880_] = _e1345_.member_1_;
                    if _e885_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e884_] = 0f;
                    if _e889_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e888_] = 0f;
                    workgroupBarrier();
                    if (_e110_ == 0u) {
                        phi_4112_ = type_15_(0u, select(_e151_, 256u, (256u < _e151_)));
                        phi_4115_ = type_23_(array<f32, 4>(0f, 0f, 0f, 0f));
                        phi_4117_ = type_23_(array<f32, 4>(0f, 0f, 0f, 0f));
                        loop {
                            let _e1351_ = phi_4112_;
                            let _e1353_ = phi_4115_;
                            let _e1355_ = phi_4117_;
                            if (_e1351_.member < _e1351_.member_1_) {
                                phi_4113_ = type_15_((_e1351_.member + 1u), _e1351_.member_1_);
                                phi_4140_ = type_15_(1u, _e1351_.member);
                            } else {
                                phi_4113_ = _e1351_;
                                phi_4140_ = type_15_(0u, u32());
                            }
                            let _e1368_ = phi_4113_;
                            let _e1370_ = phi_4140_;
                            let _e1374_ = (bitcast<i32>(_e1370_.member) != 0i);
                            if _e1374_ {
                                if (_e1370_.member_1_ < 1536u) {
                                } else {
                                    phi_10292_ = true;
                                    break;
                                }
                                let _e1377_ = scan_scratch[_e1370_.member_1_];
                                let _e1378_ = (256u + _e1370_.member_1_);
                                if (_e1378_ < 1536u) {
                                } else {
                                    phi_10292_ = true;
                                    break;
                                }
                                let _e1381_ = scan_scratch[_e1378_];
                                let _e1382_ = (512u + _e1370_.member_1_);
                                if (_e1382_ < 1536u) {
                                } else {
                                    phi_10292_ = true;
                                    break;
                                }
                                let _e1385_ = scan_scratch[_e1382_];
                                let _e1386_ = (768u + _e1370_.member_1_);
                                if (_e1386_ < 1536u) {
                                } else {
                                    phi_10292_ = true;
                                    break;
                                }
                                let _e1389_ = scan_scratch[_e1386_];
                                let _e1390_ = (_e736_ * _e1377_);
                                let _e1391_ = (_e736_ * _e1381_);
                                let _e1394_ = bitcast<u32>((_e625_ * _e1385_));
                                let _e1395_ = (_e1394_ & 2139095040u);
                                let _e1396_ = (_e1395_ == 2139095040u);
                                if _e1396_ {
                                    phi_4193_ = true;
                                } else {
                                    phi_4193_ = (_e1395_ == 0u);
                                }
                                let _e1399_ = phi_4193_;
                                if _e1396_ {
                                    phi_4209_ = true;
                                } else {
                                    phi_4209_ = (_e1395_ == 0u);
                                }
                                let _e1404_ = phi_4209_;
                                if _e1396_ {
                                    phi_4225_ = true;
                                } else {
                                    phi_4225_ = (_e1395_ == 0u);
                                }
                                let _e1409_ = phi_4225_;
                                if _e1396_ {
                                    phi_4241_ = true;
                                } else {
                                    phi_4241_ = (_e1395_ == 0u);
                                }
                                let _e1414_ = phi_4241_;
                                let _e1419_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1394_, 0u, _e1399_))) & 2147483647u));
                                let _e1422_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1394_, 0u, _e1404_))) & 2147483647u));
                                let _e1425_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1394_, 0u, _e1409_))) & 2147483647u));
                                let _e1428_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1394_, 0u, _e1414_))) & 2147483647u));
                                if (_e1419_ != _e1419_) {
                                    phi_7513_ = true;
                                } else {
                                    phi_7513_ = (1000000000000000000f <= _e1419_);
                                }
                                let _e1432_ = phi_7513_;
                                if (_e1422_ != _e1422_) {
                                    phi_7528_ = true;
                                } else {
                                    phi_7528_ = (1000000000000000000f <= _e1422_);
                                }
                                let _e1437_ = phi_7528_;
                                if (_e1425_ != _e1425_) {
                                    phi_7543_ = true;
                                } else {
                                    phi_7543_ = (1000000000000000000f <= _e1425_);
                                }
                                let _e1442_ = phi_7543_;
                                if (_e1428_ != _e1428_) {
                                    phi_7558_ = true;
                                } else {
                                    phi_7558_ = (1000000000000000000f <= _e1428_);
                                }
                                let _e1447_ = phi_7558_;
                                let _e1453_ = (_e553_ <= 0f);
                                let _e1454_ = select((_e553_ * select(_e1419_, 1000000000000000000f, _e1432_)), 0f, _e1453_);
                                let _e1455_ = select((_e553_ * select(_e1422_, 1000000000000000000f, _e1437_)), 0f, _e1453_);
                                let _e1456_ = select((_e553_ * select(_e1425_, 1000000000000000000f, _e1442_)), 0f, _e1453_);
                                let _e1457_ = select((_e553_ * select(_e1428_, 1000000000000000000f, _e1447_)), 0f, _e1453_);
                                let _e1458_ = (1f + _e1454_);
                                let _e1459_ = (1f + _e1455_);
                                let _e1460_ = (1f + _e1456_);
                                let _e1461_ = (1f + _e1457_);
                                let _e1464_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1458_)));
                                let _e1467_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1459_)));
                                let _e1470_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1460_)));
                                let _e1473_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1461_)));
                                let _e1483_ = (_e1464_ + (_e1464_ * (1f - (_e1458_ * _e1464_))));
                                let _e1485_ = (_e1467_ + (_e1467_ * (1f - (_e1459_ * _e1467_))));
                                let _e1487_ = (_e1470_ + (_e1470_ * (1f - (_e1460_ * _e1470_))));
                                let _e1489_ = (_e1473_ + (_e1473_ * (1f - (_e1461_ * _e1473_))));
                                let _e1515_ = (1f - (_e541_ * select((_e1483_ + (_e1483_ * (1f - (_e1458_ * _e1483_)))), 1f, (_e1454_ <= 0f))));
                                let _e1517_ = (1f - (_e541_ * select((_e1485_ + (_e1485_ * (1f - (_e1459_ * _e1485_)))), 1f, (_e1455_ <= 0f))));
                                let _e1519_ = (1f - (_e541_ * select((_e1487_ + (_e1487_ * (1f - (_e1460_ * _e1487_)))), 1f, (_e1456_ <= 0f))));
                                let _e1521_ = (1f - (_e541_ * select((_e1489_ + (_e1489_ * (1f - (_e1461_ * _e1489_)))), 1f, (_e1457_ <= 0f))));
                                if (_e1515_ != _e1515_) {
                                    phi_7573_ = true;
                                } else {
                                    phi_7573_ = (0f >= _e1515_);
                                }
                                let _e1525_ = phi_7573_;
                                let _e1526_ = select(_e1515_, 0f, _e1525_);
                                if (_e1517_ != _e1517_) {
                                    phi_7588_ = true;
                                } else {
                                    phi_7588_ = (0f >= _e1517_);
                                }
                                let _e1530_ = phi_7588_;
                                let _e1531_ = select(_e1517_, 0f, _e1530_);
                                if (_e1519_ != _e1519_) {
                                    phi_7603_ = true;
                                } else {
                                    phi_7603_ = (0f >= _e1519_);
                                }
                                let _e1535_ = phi_7603_;
                                let _e1536_ = select(_e1519_, 0f, _e1535_);
                                if (_e1521_ != _e1521_) {
                                    phi_7618_ = true;
                                } else {
                                    phi_7618_ = (0f >= _e1521_);
                                }
                                let _e1540_ = phi_7618_;
                                let _e1541_ = select(_e1521_, 0f, _e1540_);
                                if (_e1526_ != _e1526_) {
                                    phi_7633_ = true;
                                } else {
                                    phi_7633_ = (1f <= _e1526_);
                                }
                                let _e1545_ = phi_7633_;
                                let _e1546_ = select(_e1526_, 1f, _e1545_);
                                if (_e1531_ != _e1531_) {
                                    phi_7648_ = true;
                                } else {
                                    phi_7648_ = (1f <= _e1531_);
                                }
                                let _e1550_ = phi_7648_;
                                let _e1551_ = select(_e1531_, 1f, _e1550_);
                                if (_e1536_ != _e1536_) {
                                    phi_7663_ = true;
                                } else {
                                    phi_7663_ = (1f <= _e1536_);
                                }
                                let _e1555_ = phi_7663_;
                                let _e1556_ = select(_e1536_, 1f, _e1555_);
                                if (_e1541_ != _e1541_) {
                                    phi_7678_ = true;
                                } else {
                                    phi_7678_ = (1f <= _e1541_);
                                }
                                let _e1560_ = phi_7678_;
                                let _e1561_ = select(_e1541_, 1f, _e1560_);
                                let _e1564_ = (_e535_ * _e1355_.member[0]);
                                let _e1567_ = (_e535_ * _e1355_.member[1]);
                                let _e1570_ = (_e535_ * _e1355_.member[2]);
                                let _e1573_ = (_e535_ * _e1355_.member[3]);
                                let _e1574_ = (1f - _e559_);
                                let _e1575_ = (select(select(select(0f, 1f, (1f <= _e475_)), _e475_, (_e475_ <= 1f)), 0f, (_e475_ <= 0f)) * _e1574_);
                                let _e1577_ = (_e1390_ - (_e1575_ * _e1564_));
                                let _e1579_ = (_e1390_ - (_e1575_ * _e1567_));
                                let _e1581_ = (_e1390_ - (_e1575_ * _e1570_));
                                let _e1583_ = (_e1390_ - (_e1575_ * _e1573_));
                                if (_e1577_ != _e1577_) {
                                    phi_7693_ = true;
                                } else {
                                    phi_7693_ = (-1f >= _e1577_);
                                }
                                let _e1587_ = phi_7693_;
                                let _e1588_ = select(_e1577_, -1f, _e1587_);
                                if (_e1579_ != _e1579_) {
                                    phi_7708_ = true;
                                } else {
                                    phi_7708_ = (-1f >= _e1579_);
                                }
                                let _e1592_ = phi_7708_;
                                let _e1593_ = select(_e1579_, -1f, _e1592_);
                                if (_e1581_ != _e1581_) {
                                    phi_7723_ = true;
                                } else {
                                    phi_7723_ = (-1f >= _e1581_);
                                }
                                let _e1597_ = phi_7723_;
                                let _e1598_ = select(_e1581_, -1f, _e1597_);
                                if (_e1583_ != _e1583_) {
                                    phi_7738_ = true;
                                } else {
                                    phi_7738_ = (-1f >= _e1583_);
                                }
                                let _e1602_ = phi_7738_;
                                let _e1603_ = select(_e1583_, -1f, _e1602_);
                                if (_e1588_ != _e1588_) {
                                    phi_7753_ = true;
                                } else {
                                    phi_7753_ = (1f <= _e1588_);
                                }
                                let _e1607_ = phi_7753_;
                                let _e1608_ = select(_e1588_, 1f, _e1607_);
                                if (_e1593_ != _e1593_) {
                                    phi_7768_ = true;
                                } else {
                                    phi_7768_ = (1f <= _e1593_);
                                }
                                let _e1612_ = phi_7768_;
                                let _e1613_ = select(_e1593_, 1f, _e1612_);
                                if (_e1598_ != _e1598_) {
                                    phi_7783_ = true;
                                } else {
                                    phi_7783_ = (1f <= _e1598_);
                                }
                                let _e1617_ = phi_7783_;
                                let _e1618_ = select(_e1598_, 1f, _e1617_);
                                if (_e1603_ != _e1603_) {
                                    phi_7798_ = true;
                                } else {
                                    phi_7798_ = (1f <= _e1603_);
                                }
                                let _e1622_ = phi_7798_;
                                let _e1623_ = select(_e1603_, 1f, _e1622_);
                                let _e1653_ = select(0f, _e1577_, (bitcast<f32>((bitcast<u32>(_e1577_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1655_ = select(0f, _e1579_, (bitcast<f32>((bitcast<u32>(_e1579_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1657_ = select(0f, _e1581_, (bitcast<f32>((bitcast<u32>(_e1581_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1659_ = select(0f, _e1583_, (bitcast<f32>((bitcast<u32>(_e1583_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e1660_ = (_e1653_ * 499.99997f);
                                let _e1661_ = (_e1655_ * 499.99997f);
                                let _e1662_ = (_e1657_ * 499.99997f);
                                let _e1663_ = (_e1659_ * 499.99997f);
                                if (_e1660_ != _e1660_) {
                                    phi_7813_ = true;
                                } else {
                                    phi_7813_ = (0f >= _e1660_);
                                }
                                let _e1667_ = phi_7813_;
                                let _e1668_ = select(_e1660_, 0f, _e1667_);
                                if (_e1661_ != _e1661_) {
                                    phi_7828_ = true;
                                } else {
                                    phi_7828_ = (0f >= _e1661_);
                                }
                                let _e1672_ = phi_7828_;
                                let _e1673_ = select(_e1661_, 0f, _e1672_);
                                if (_e1662_ != _e1662_) {
                                    phi_7843_ = true;
                                } else {
                                    phi_7843_ = (0f >= _e1662_);
                                }
                                let _e1677_ = phi_7843_;
                                let _e1678_ = select(_e1662_, 0f, _e1677_);
                                if (_e1663_ != _e1663_) {
                                    phi_7858_ = true;
                                } else {
                                    phi_7858_ = (0f >= _e1663_);
                                }
                                let _e1682_ = phi_7858_;
                                let _e1683_ = select(_e1663_, 0f, _e1682_);
                                if (_e1668_ != _e1668_) {
                                    phi_7873_ = true;
                                } else {
                                    phi_7873_ = (1f <= _e1668_);
                                }
                                let _e1687_ = phi_7873_;
                                let _e1688_ = select(_e1668_, 1f, _e1687_);
                                if (_e1673_ != _e1673_) {
                                    phi_7888_ = true;
                                } else {
                                    phi_7888_ = (1f <= _e1673_);
                                }
                                let _e1692_ = phi_7888_;
                                let _e1693_ = select(_e1673_, 1f, _e1692_);
                                if (_e1678_ != _e1678_) {
                                    phi_7903_ = true;
                                } else {
                                    phi_7903_ = (1f <= _e1678_);
                                }
                                let _e1697_ = phi_7903_;
                                let _e1698_ = select(_e1678_, 1f, _e1697_);
                                if (_e1683_ != _e1683_) {
                                    phi_7918_ = true;
                                } else {
                                    phi_7918_ = (1f <= _e1683_);
                                }
                                let _e1702_ = phi_7918_;
                                let _e1703_ = select(_e1683_, 1f, _e1702_);
                                let _e1724_ = (_e1653_ - 0.002f);
                                let _e1725_ = (_e1655_ - 0.002f);
                                let _e1726_ = (_e1657_ - 0.002f);
                                let _e1727_ = (_e1659_ - 0.002f);
                                if (_e1724_ != _e1724_) {
                                    phi_7933_ = true;
                                } else {
                                    phi_7933_ = (0f >= _e1724_);
                                }
                                let _e1731_ = phi_7933_;
                                if (_e1725_ != _e1725_) {
                                    phi_7948_ = true;
                                } else {
                                    phi_7948_ = (0f >= _e1725_);
                                }
                                let _e1736_ = phi_7948_;
                                if (_e1726_ != _e1726_) {
                                    phi_7963_ = true;
                                } else {
                                    phi_7963_ = (0f >= _e1726_);
                                }
                                let _e1741_ = phi_7963_;
                                if (_e1727_ != _e1727_) {
                                    phi_7978_ = true;
                                } else {
                                    phi_7978_ = (0f >= _e1727_);
                                }
                                let _e1746_ = phi_7978_;
                                let _e1748_ = ((0.001f * (((_e1688_ * _e1688_) * _e1688_) * (2f - _e1688_))) + select(_e1724_, 0f, _e1731_));
                                let _e1749_ = ((0.001f * (((_e1693_ * _e1693_) * _e1693_) * (2f - _e1693_))) + select(_e1725_, 0f, _e1736_));
                                let _e1750_ = ((0.001f * (((_e1698_ * _e1698_) * _e1698_) * (2f - _e1698_))) + select(_e1726_, 0f, _e1741_));
                                let _e1751_ = ((0.001f * (((_e1703_ * _e1703_) * _e1703_) * (2f - _e1703_))) + select(_e1727_, 0f, _e1746_));
                                let _e1764_ = (_e559_ <= 0f);
                                let _e1789_ = bitcast<u32>((((1f - (_e559_ * _e1546_)) * _e1564_) + (_e1546_ * select(((_e1574_ * _e1748_) + (_e559_ * (_e1608_ * (1f - (0.33333334f * (_e1608_ * _e1608_)))))), _e1748_, _e1764_))));
                                let _e1790_ = (_e1789_ & 2139095040u);
                                if (_e1790_ == 2139095040u) {
                                    phi_4648_ = true;
                                } else {
                                    phi_4648_ = (_e1790_ == 0u);
                                }
                                let _e1794_ = phi_4648_;
                                let _e1796_ = bitcast<f32>(select(_e1789_, 0u, _e1794_));
                                let _e1797_ = bitcast<u32>((((1f - (_e559_ * _e1551_)) * _e1567_) + (_e1551_ * select(((_e1574_ * _e1749_) + (_e559_ * (_e1613_ * (1f - (0.33333334f * (_e1613_ * _e1613_)))))), _e1749_, _e1764_))));
                                let _e1798_ = (_e1797_ & 2139095040u);
                                if (_e1798_ == 2139095040u) {
                                    phi_4664_ = true;
                                } else {
                                    phi_4664_ = (_e1798_ == 0u);
                                }
                                let _e1802_ = phi_4664_;
                                let _e1805_ = bitcast<u32>((((1f - (_e559_ * _e1556_)) * _e1570_) + (_e1556_ * select(((_e1574_ * _e1750_) + (_e559_ * (_e1618_ * (1f - (0.33333334f * (_e1618_ * _e1618_)))))), _e1750_, _e1764_))));
                                let _e1806_ = (_e1805_ & 2139095040u);
                                if (_e1806_ == 2139095040u) {
                                    phi_4680_ = true;
                                } else {
                                    phi_4680_ = (_e1806_ == 0u);
                                }
                                let _e1810_ = phi_4680_;
                                let _e1813_ = bitcast<u32>((((1f - (_e559_ * _e1561_)) * _e1573_) + (_e1561_ * select(((_e1574_ * _e1751_) + (_e559_ * (_e1623_ * (1f - (0.33333334f * (_e1623_ * _e1623_)))))), _e1751_, _e1764_))));
                                let _e1814_ = (_e1813_ & 2139095040u);
                                if (_e1814_ == 2139095040u) {
                                    phi_4696_ = true;
                                } else {
                                    phi_4696_ = (_e1814_ == 0u);
                                }
                                let _e1818_ = phi_4696_;
                                let _e1823_ = bitcast<u32>((_e625_ * _e1389_));
                                let _e1824_ = (_e1823_ & 2139095040u);
                                let _e1825_ = (_e1824_ == 2139095040u);
                                if _e1825_ {
                                    phi_4718_ = true;
                                } else {
                                    phi_4718_ = (_e1824_ == 0u);
                                }
                                let _e1828_ = phi_4718_;
                                if _e1825_ {
                                    phi_4734_ = true;
                                } else {
                                    phi_4734_ = (_e1824_ == 0u);
                                }
                                let _e1833_ = phi_4734_;
                                if _e1825_ {
                                    phi_4750_ = true;
                                } else {
                                    phi_4750_ = (_e1824_ == 0u);
                                }
                                let _e1838_ = phi_4750_;
                                if _e1825_ {
                                    phi_4766_ = true;
                                } else {
                                    phi_4766_ = (_e1824_ == 0u);
                                }
                                let _e1843_ = phi_4766_;
                                let _e1848_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1823_, 0u, _e1828_))) & 2147483647u));
                                let _e1851_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1823_, 0u, _e1833_))) & 2147483647u));
                                let _e1854_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1823_, 0u, _e1838_))) & 2147483647u));
                                let _e1857_ = bitcast<f32>((bitcast<u32>(bitcast<f32>(select(_e1823_, 0u, _e1843_))) & 2147483647u));
                                if (_e1848_ != _e1848_) {
                                    phi_7993_ = true;
                                } else {
                                    phi_7993_ = (1000000000000000000f <= _e1848_);
                                }
                                let _e1861_ = phi_7993_;
                                if (_e1851_ != _e1851_) {
                                    phi_8008_ = true;
                                } else {
                                    phi_8008_ = (1000000000000000000f <= _e1851_);
                                }
                                let _e1866_ = phi_8008_;
                                if (_e1854_ != _e1854_) {
                                    phi_8023_ = true;
                                } else {
                                    phi_8023_ = (1000000000000000000f <= _e1854_);
                                }
                                let _e1871_ = phi_8023_;
                                if (_e1857_ != _e1857_) {
                                    phi_8038_ = true;
                                } else {
                                    phi_8038_ = (1000000000000000000f <= _e1857_);
                                }
                                let _e1876_ = phi_8038_;
                                let _e1882_ = select((_e553_ * select(_e1848_, 1000000000000000000f, _e1861_)), 0f, _e1453_);
                                let _e1883_ = select((_e553_ * select(_e1851_, 1000000000000000000f, _e1866_)), 0f, _e1453_);
                                let _e1884_ = select((_e553_ * select(_e1854_, 1000000000000000000f, _e1871_)), 0f, _e1453_);
                                let _e1885_ = select((_e553_ * select(_e1857_, 1000000000000000000f, _e1876_)), 0f, _e1453_);
                                let _e1886_ = (1f + _e1882_);
                                let _e1887_ = (1f + _e1883_);
                                let _e1888_ = (1f + _e1884_);
                                let _e1889_ = (1f + _e1885_);
                                let _e1892_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1886_)));
                                let _e1895_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1887_)));
                                let _e1898_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1888_)));
                                let _e1901_ = bitcast<f32>((2129859011u - bitcast<u32>(_e1889_)));
                                let _e1911_ = (_e1892_ + (_e1892_ * (1f - (_e1886_ * _e1892_))));
                                let _e1913_ = (_e1895_ + (_e1895_ * (1f - (_e1887_ * _e1895_))));
                                let _e1915_ = (_e1898_ + (_e1898_ * (1f - (_e1888_ * _e1898_))));
                                let _e1917_ = (_e1901_ + (_e1901_ * (1f - (_e1889_ * _e1901_))));
                                let _e1943_ = (1f - (_e541_ * select((_e1911_ + (_e1911_ * (1f - (_e1886_ * _e1911_)))), 1f, (_e1882_ <= 0f))));
                                let _e1945_ = (1f - (_e541_ * select((_e1913_ + (_e1913_ * (1f - (_e1887_ * _e1913_)))), 1f, (_e1883_ <= 0f))));
                                let _e1947_ = (1f - (_e541_ * select((_e1915_ + (_e1915_ * (1f - (_e1888_ * _e1915_)))), 1f, (_e1884_ <= 0f))));
                                let _e1949_ = (1f - (_e541_ * select((_e1917_ + (_e1917_ * (1f - (_e1889_ * _e1917_)))), 1f, (_e1885_ <= 0f))));
                                if (_e1943_ != _e1943_) {
                                    phi_8053_ = true;
                                } else {
                                    phi_8053_ = (0f >= _e1943_);
                                }
                                let _e1953_ = phi_8053_;
                                let _e1954_ = select(_e1943_, 0f, _e1953_);
                                if (_e1945_ != _e1945_) {
                                    phi_8068_ = true;
                                } else {
                                    phi_8068_ = (0f >= _e1945_);
                                }
                                let _e1958_ = phi_8068_;
                                let _e1959_ = select(_e1945_, 0f, _e1958_);
                                if (_e1947_ != _e1947_) {
                                    phi_8083_ = true;
                                } else {
                                    phi_8083_ = (0f >= _e1947_);
                                }
                                let _e1963_ = phi_8083_;
                                let _e1964_ = select(_e1947_, 0f, _e1963_);
                                if (_e1949_ != _e1949_) {
                                    phi_8098_ = true;
                                } else {
                                    phi_8098_ = (0f >= _e1949_);
                                }
                                let _e1968_ = phi_8098_;
                                let _e1969_ = select(_e1949_, 0f, _e1968_);
                                if (_e1954_ != _e1954_) {
                                    phi_8113_ = true;
                                } else {
                                    phi_8113_ = (1f <= _e1954_);
                                }
                                let _e1973_ = phi_8113_;
                                let _e1974_ = select(_e1954_, 1f, _e1973_);
                                if (_e1959_ != _e1959_) {
                                    phi_8128_ = true;
                                } else {
                                    phi_8128_ = (1f <= _e1959_);
                                }
                                let _e1978_ = phi_8128_;
                                let _e1979_ = select(_e1959_, 1f, _e1978_);
                                if (_e1964_ != _e1964_) {
                                    phi_8143_ = true;
                                } else {
                                    phi_8143_ = (1f <= _e1964_);
                                }
                                let _e1983_ = phi_8143_;
                                let _e1984_ = select(_e1964_, 1f, _e1983_);
                                if (_e1969_ != _e1969_) {
                                    phi_8158_ = true;
                                } else {
                                    phi_8158_ = (1f <= _e1969_);
                                }
                                let _e1988_ = phi_8158_;
                                let _e1989_ = select(_e1969_, 1f, _e1988_);
                                let _e1992_ = (_e535_ * _e1353_.member[0]);
                                let _e1995_ = (_e535_ * _e1353_.member[1]);
                                let _e1998_ = (_e535_ * _e1353_.member[2]);
                                let _e2001_ = (_e535_ * _e1353_.member[3]);
                                let _e2003_ = (_e1391_ - (_e1575_ * _e1992_));
                                let _e2005_ = (_e1391_ - (_e1575_ * _e1995_));
                                let _e2007_ = (_e1391_ - (_e1575_ * _e1998_));
                                let _e2009_ = (_e1391_ - (_e1575_ * _e2001_));
                                if (_e2003_ != _e2003_) {
                                    phi_8173_ = true;
                                } else {
                                    phi_8173_ = (-1f >= _e2003_);
                                }
                                let _e2013_ = phi_8173_;
                                let _e2014_ = select(_e2003_, -1f, _e2013_);
                                if (_e2005_ != _e2005_) {
                                    phi_8188_ = true;
                                } else {
                                    phi_8188_ = (-1f >= _e2005_);
                                }
                                let _e2018_ = phi_8188_;
                                let _e2019_ = select(_e2005_, -1f, _e2018_);
                                if (_e2007_ != _e2007_) {
                                    phi_8203_ = true;
                                } else {
                                    phi_8203_ = (-1f >= _e2007_);
                                }
                                let _e2023_ = phi_8203_;
                                let _e2024_ = select(_e2007_, -1f, _e2023_);
                                if (_e2009_ != _e2009_) {
                                    phi_8218_ = true;
                                } else {
                                    phi_8218_ = (-1f >= _e2009_);
                                }
                                let _e2028_ = phi_8218_;
                                let _e2029_ = select(_e2009_, -1f, _e2028_);
                                if (_e2014_ != _e2014_) {
                                    phi_8233_ = true;
                                } else {
                                    phi_8233_ = (1f <= _e2014_);
                                }
                                let _e2033_ = phi_8233_;
                                let _e2034_ = select(_e2014_, 1f, _e2033_);
                                if (_e2019_ != _e2019_) {
                                    phi_8248_ = true;
                                } else {
                                    phi_8248_ = (1f <= _e2019_);
                                }
                                let _e2038_ = phi_8248_;
                                let _e2039_ = select(_e2019_, 1f, _e2038_);
                                if (_e2024_ != _e2024_) {
                                    phi_8263_ = true;
                                } else {
                                    phi_8263_ = (1f <= _e2024_);
                                }
                                let _e2043_ = phi_8263_;
                                let _e2044_ = select(_e2024_, 1f, _e2043_);
                                if (_e2029_ != _e2029_) {
                                    phi_8278_ = true;
                                } else {
                                    phi_8278_ = (1f <= _e2029_);
                                }
                                let _e2048_ = phi_8278_;
                                let _e2049_ = select(_e2029_, 1f, _e2048_);
                                let _e2079_ = select(0f, _e2003_, (bitcast<f32>((bitcast<u32>(_e2003_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e2081_ = select(0f, _e2005_, (bitcast<f32>((bitcast<u32>(_e2005_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e2083_ = select(0f, _e2007_, (bitcast<f32>((bitcast<u32>(_e2007_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e2085_ = select(0f, _e2009_, (bitcast<f32>((bitcast<u32>(_e2009_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                                let _e2086_ = (_e2079_ * 499.99997f);
                                let _e2087_ = (_e2081_ * 499.99997f);
                                let _e2088_ = (_e2083_ * 499.99997f);
                                let _e2089_ = (_e2085_ * 499.99997f);
                                if (_e2086_ != _e2086_) {
                                    phi_8293_ = true;
                                } else {
                                    phi_8293_ = (0f >= _e2086_);
                                }
                                let _e2093_ = phi_8293_;
                                let _e2094_ = select(_e2086_, 0f, _e2093_);
                                if (_e2087_ != _e2087_) {
                                    phi_8308_ = true;
                                } else {
                                    phi_8308_ = (0f >= _e2087_);
                                }
                                let _e2098_ = phi_8308_;
                                let _e2099_ = select(_e2087_, 0f, _e2098_);
                                if (_e2088_ != _e2088_) {
                                    phi_8323_ = true;
                                } else {
                                    phi_8323_ = (0f >= _e2088_);
                                }
                                let _e2103_ = phi_8323_;
                                let _e2104_ = select(_e2088_, 0f, _e2103_);
                                if (_e2089_ != _e2089_) {
                                    phi_8338_ = true;
                                } else {
                                    phi_8338_ = (0f >= _e2089_);
                                }
                                let _e2108_ = phi_8338_;
                                let _e2109_ = select(_e2089_, 0f, _e2108_);
                                if (_e2094_ != _e2094_) {
                                    phi_8353_ = true;
                                } else {
                                    phi_8353_ = (1f <= _e2094_);
                                }
                                let _e2113_ = phi_8353_;
                                let _e2114_ = select(_e2094_, 1f, _e2113_);
                                if (_e2099_ != _e2099_) {
                                    phi_8368_ = true;
                                } else {
                                    phi_8368_ = (1f <= _e2099_);
                                }
                                let _e2118_ = phi_8368_;
                                let _e2119_ = select(_e2099_, 1f, _e2118_);
                                if (_e2104_ != _e2104_) {
                                    phi_8383_ = true;
                                } else {
                                    phi_8383_ = (1f <= _e2104_);
                                }
                                let _e2123_ = phi_8383_;
                                let _e2124_ = select(_e2104_, 1f, _e2123_);
                                if (_e2109_ != _e2109_) {
                                    phi_8398_ = true;
                                } else {
                                    phi_8398_ = (1f <= _e2109_);
                                }
                                let _e2128_ = phi_8398_;
                                let _e2129_ = select(_e2109_, 1f, _e2128_);
                                let _e2150_ = (_e2079_ - 0.002f);
                                let _e2151_ = (_e2081_ - 0.002f);
                                let _e2152_ = (_e2083_ - 0.002f);
                                let _e2153_ = (_e2085_ - 0.002f);
                                if (_e2150_ != _e2150_) {
                                    phi_8413_ = true;
                                } else {
                                    phi_8413_ = (0f >= _e2150_);
                                }
                                let _e2157_ = phi_8413_;
                                if (_e2151_ != _e2151_) {
                                    phi_8428_ = true;
                                } else {
                                    phi_8428_ = (0f >= _e2151_);
                                }
                                let _e2162_ = phi_8428_;
                                if (_e2152_ != _e2152_) {
                                    phi_8443_ = true;
                                } else {
                                    phi_8443_ = (0f >= _e2152_);
                                }
                                let _e2167_ = phi_8443_;
                                if (_e2153_ != _e2153_) {
                                    phi_8458_ = true;
                                } else {
                                    phi_8458_ = (0f >= _e2153_);
                                }
                                let _e2172_ = phi_8458_;
                                let _e2174_ = ((0.001f * (((_e2114_ * _e2114_) * _e2114_) * (2f - _e2114_))) + select(_e2150_, 0f, _e2157_));
                                let _e2175_ = ((0.001f * (((_e2119_ * _e2119_) * _e2119_) * (2f - _e2119_))) + select(_e2151_, 0f, _e2162_));
                                let _e2176_ = ((0.001f * (((_e2124_ * _e2124_) * _e2124_) * (2f - _e2124_))) + select(_e2152_, 0f, _e2167_));
                                let _e2177_ = ((0.001f * (((_e2129_ * _e2129_) * _e2129_) * (2f - _e2129_))) + select(_e2153_, 0f, _e2172_));
                                let _e2214_ = bitcast<u32>((((1f - (_e559_ * _e1974_)) * _e1992_) + (_e1974_ * select(((_e1574_ * _e2174_) + (_e559_ * (_e2034_ * (1f - (0.33333334f * (_e2034_ * _e2034_)))))), _e2174_, _e1764_))));
                                let _e2215_ = (_e2214_ & 2139095040u);
                                if (_e2215_ == 2139095040u) {
                                    phi_5173_ = true;
                                } else {
                                    phi_5173_ = (_e2215_ == 0u);
                                }
                                let _e2219_ = phi_5173_;
                                let _e2221_ = bitcast<f32>(select(_e2214_, 0u, _e2219_));
                                let _e2222_ = bitcast<u32>((((1f - (_e559_ * _e1979_)) * _e1995_) + (_e1979_ * select(((_e1574_ * _e2175_) + (_e559_ * (_e2039_ * (1f - (0.33333334f * (_e2039_ * _e2039_)))))), _e2175_, _e1764_))));
                                let _e2223_ = (_e2222_ & 2139095040u);
                                if (_e2223_ == 2139095040u) {
                                    phi_5189_ = true;
                                } else {
                                    phi_5189_ = (_e2223_ == 0u);
                                }
                                let _e2227_ = phi_5189_;
                                let _e2230_ = bitcast<u32>((((1f - (_e559_ * _e1984_)) * _e1998_) + (_e1984_ * select(((_e1574_ * _e2176_) + (_e559_ * (_e2044_ * (1f - (0.33333334f * (_e2044_ * _e2044_)))))), _e2176_, _e1764_))));
                                let _e2231_ = (_e2230_ & 2139095040u);
                                if (_e2231_ == 2139095040u) {
                                    phi_5205_ = true;
                                } else {
                                    phi_5205_ = (_e2231_ == 0u);
                                }
                                let _e2235_ = phi_5205_;
                                let _e2238_ = bitcast<u32>((((1f - (_e559_ * _e1989_)) * _e2001_) + (_e1989_ * select(((_e1574_ * _e2177_) + (_e559_ * (_e2049_ * (1f - (0.33333334f * (_e2049_ * _e2049_)))))), _e2177_, _e1764_))));
                                let _e2239_ = (_e2238_ & 2139095040u);
                                if (_e2239_ == 2139095040u) {
                                    phi_5221_ = true;
                                } else {
                                    phi_5221_ = (_e2239_ == 0u);
                                }
                                let _e2243_ = phi_5221_;
                                let _e2249_ = (0.5f * (_e1796_ + _e2221_));
                                let _e2256_ = (1024u + _e1370_.member_1_);
                                if (_e2256_ < 1536u) {
                                } else {
                                    phi_10292_ = true;
                                    break;
                                }
                                scan_scratch[_e2256_] = (_e1796_ + (_e565_ * (_e2249_ - _e1796_)));
                                let _e2259_ = (1280u + _e1370_.member_1_);
                                if (_e2259_ < 1536u) {
                                } else {
                                    phi_10292_ = true;
                                    break;
                                }
                                scan_scratch[_e2259_] = (_e2221_ + (_e565_ * (_e2249_ - _e2221_)));
                                phi_4116_ = type_23_(array<f32, 4>(_e2221_, bitcast<f32>(select(_e2222_, 0u, _e2227_)), bitcast<f32>(select(_e2230_, 0u, _e2235_)), bitcast<f32>(select(_e2238_, 0u, _e2243_))));
                                phi_4118_ = type_23_(array<f32, 4>(_e1796_, bitcast<f32>(select(_e1797_, 0u, _e1802_)), bitcast<f32>(select(_e1805_, 0u, _e1810_)), bitcast<f32>(select(_e1813_, 0u, _e1818_))));
                            } else {
                                phi_4116_ = type_23_();
                                phi_4118_ = type_23_();
                            }
                            let _e2263_ = phi_4116_;
                            let _e2265_ = phi_4118_;
                            phi_4112_ = _e1368_;
                            phi_4115_ = _e2263_;
                            phi_4117_ = _e2265_;
                            phi_10292_ = _e1306_;
                            if !(_e1374_) {
                                break;
                            }
                        }
                        let _e2268_ = phi_10292_;
                        phi_10497_ = _e2268_;
                        if _e2268_ {
                            break;
                        }
                        phi_10720_ = _e2268_;
                    } else {
                        phi_10720_ = _e1306_;
                    }
                    let _e2270_ = phi_10720_;
                    workgroupBarrier();
                    if _e155_ {
                        if _e885_ {
                        } else {
                            phi_10497_ = true;
                            break;
                        }
                        let _e2271_ = scan_scratch[_e884_];
                        phi_5309_ = _e2271_;
                    } else {
                        phi_5309_ = 0f;
                    }
                    let _e2273_ = phi_5309_;
                    if _e155_ {
                        if _e889_ {
                        } else {
                            phi_10497_ = true;
                            break;
                        }
                        let _e2274_ = scan_scratch[_e888_];
                        phi_5321_ = _e2274_;
                    } else {
                        phi_5321_ = 0f;
                    }
                    let _e2276_ = phi_5321_;
                    let _e2278_ = (1f - (_e775_ * _e2273_));
                    if (_e2278_ != _e2278_) {
                        phi_8473_ = true;
                    } else {
                        phi_8473_ = (0.05f >= _e2278_);
                    }
                    let _e2282_ = phi_8473_;
                    let _e2285_ = (1f - (_e775_ * _e2276_));
                    if (_e2285_ != _e2285_) {
                        phi_8488_ = true;
                    } else {
                        phi_8488_ = (0.05f >= _e2285_);
                    }
                    let _e2289_ = phi_8488_;
                    if _e155_ {
                        let _e2294_ = (((_e1108_.member * _e814_) * select(_e2278_, 0.05f, _e2282_)) + (_e853_ * _e2273_));
                        let _e2299_ = select(0f, _e2294_, (bitcast<f32>((bitcast<u32>(_e2294_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                        let _e2301_ = select(_e2299_, -4096f, (_e2299_ < -4096f));
                        phi_5359_ = select(_e2301_, 4096f, (_e2301_ > 4096f));
                    } else {
                        phi_5359_ = 0f;
                    }
                    let _e2305_ = phi_5359_;
                    if _e155_ {
                        let _e2309_ = (((_e1345_.member * _e814_) * select(_e2285_, 0.05f, _e2289_)) + (_e853_ * _e2276_));
                        let _e2314_ = select(0f, _e2309_, (bitcast<f32>((bitcast<u32>(_e2309_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                        let _e2316_ = select(_e2314_, -4096f, (_e2314_ < -4096f));
                        phi_5391_ = select(_e2316_, 4096f, (_e2316_ > 4096f));
                    } else {
                        phi_5391_ = 0f;
                    }
                    let _e2320_ = phi_5391_;
                    workgroupBarrier();
                    if _e869_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e867_] = _e2305_;
                    if _e873_ {
                    } else {
                        phi_10497_ = true;
                        break;
                    }
                    scan_scratch[_e872_] = _e2320_;
                    workgroupBarrier();
                    let _e2321_ = (_e110_ > 0u);
                    if _e2321_ {
                        if _e155_ {
                            let _e2322_ = (_e110_ - 1u);
                            if (_e2322_ < 1536u) {
                            } else {
                                phi_10497_ = true;
                                break;
                            }
                            let _e2325_ = scan_scratch[_e2322_];
                            phi_5420_ = _e2325_;
                        } else {
                            phi_5420_ = f32();
                        }
                        let _e2327_ = phi_5420_;
                        phi_5422_ = _e2327_;
                        phi_5423_ = select(true, false, _e155_);
                    } else {
                        phi_5422_ = f32();
                        phi_5423_ = true;
                    }
                    let _e2330_ = phi_5422_;
                    let _e2332_ = phi_5423_;
                    let _e2333_ = select(_e2330_, 0f, _e2332_);
                    if _e2321_ {
                        if _e155_ {
                            let _e2334_ = (_e110_ + 255u);
                            if (_e2334_ < 1536u) {
                            } else {
                                phi_10497_ = true;
                                break;
                            }
                            let _e2337_ = scan_scratch[_e2334_];
                            phi_5444_ = _e2337_;
                        } else {
                            phi_5444_ = f32();
                        }
                        let _e2339_ = phi_5444_;
                        phi_5446_ = _e2339_;
                        phi_5447_ = select(true, false, _e155_);
                    } else {
                        phi_5446_ = f32();
                        phi_5447_ = true;
                    }
                    let _e2342_ = phi_5446_;
                    let _e2344_ = phi_5447_;
                    let _e2345_ = select(_e2342_, 0f, _e2344_);
                    let _e2350_ = select(0f, _e2333_, (bitcast<f32>((bitcast<u32>(_e2333_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                    if (_e2350_ != _e2350_) {
                        phi_8503_ = true;
                    } else {
                        phi_8503_ = (-4096f >= _e2350_);
                    }
                    let _e2354_ = phi_8503_;
                    let _e2355_ = select(_e2350_, -4096f, _e2354_);
                    if (_e2355_ != _e2355_) {
                        phi_8563_ = true;
                    } else {
                        phi_8563_ = (4096f <= _e2355_);
                    }
                    let _e2359_ = phi_8563_;
                    let _e2360_ = select(_e2355_, 4096f, _e2359_);
                    let _e2365_ = select(0f, _e2305_, (bitcast<f32>((bitcast<u32>(_e2305_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                    if (_e2365_ != _e2365_) {
                        phi_8623_ = true;
                    } else {
                        phi_8623_ = (-4096f >= _e2365_);
                    }
                    let _e2369_ = phi_8623_;
                    let _e2370_ = select(_e2365_, -4096f, _e2369_);
                    if (_e2370_ != _e2370_) {
                        phi_8683_ = true;
                    } else {
                        phi_8683_ = (4096f <= _e2370_);
                    }
                    let _e2374_ = phi_8683_;
                    let _e2375_ = select(_e2370_, 4096f, _e2374_);
                    let _e2378_ = (1f + (_e2375_ * _e2375_));
                    let _e2379_ = (1f + (_e2360_ * _e2360_));
                    if (_e2378_ != _e2378_) {
                        phi_8743_ = true;
                    } else {
                        phi_8743_ = (0.000000000001f >= _e2378_);
                    }
                    let _e2383_ = phi_8743_;
                    let _e2384_ = select(_e2378_, 0.000000000001f, _e2383_);
                    let _e2385_ = (_e2384_ * 0.5f);
                    let _e2390_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2384_) >> bitcast<u32>(1i))));
                    let _e2394_ = (_e2390_ * (1.5f - (_e2385_ * (_e2390_ * _e2390_))));
                    let _e2398_ = (_e2394_ * (1.5f - (_e2385_ * (_e2394_ * _e2394_))));
                    let _e2402_ = (_e2398_ * (1.5f - (_e2385_ * (_e2398_ * _e2398_))));
                    if (_e2379_ != _e2379_) {
                        phi_8803_ = true;
                    } else {
                        phi_8803_ = (0.000000000001f >= _e2379_);
                    }
                    let _e2406_ = phi_8803_;
                    let _e2407_ = select(_e2379_, 0.000000000001f, _e2406_);
                    let _e2408_ = (_e2407_ * 0.5f);
                    let _e2413_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2407_) >> bitcast<u32>(1i))));
                    let _e2417_ = (_e2413_ * (1.5f - (_e2408_ * (_e2413_ * _e2413_))));
                    let _e2421_ = (_e2417_ * (1.5f - (_e2408_ * (_e2417_ * _e2417_))));
                    let _e2425_ = (_e2421_ * (1.5f - (_e2408_ * (_e2421_ * _e2421_))));
                    let _e2428_ = ((_e2378_ * _e2402_) + (_e2379_ * _e2425_));
                    let _e2431_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2428_)));
                    let _e2435_ = (_e2431_ + (_e2431_ * (1f - (_e2428_ * _e2431_))));
                    let _e2439_ = (_e2435_ + (_e2435_ * (1f - (_e2428_ * _e2435_))));
                    let _e2449_ = (((_e2375_ + _e2360_) * (_e2439_ + (_e2439_ * (1f - (_e2428_ * _e2439_))))) * (1f + (0.5f * (_e2402_ * _e2425_))));
                    let _e2452_ = bitcast<f32>((bitcast<u32>(_e2360_) & 2147483647u));
                    let _e2455_ = bitcast<f32>((bitcast<u32>(_e2375_) & 2147483647u));
                    if (_e2452_ != _e2452_) {
                        phi_8863_ = true;
                    } else {
                        phi_8863_ = (_e2455_ >= _e2452_);
                    }
                    let _e2459_ = phi_8863_;
                    if (_e2449_ != _e2449_) {
                        phi_8923_ = true;
                    } else {
                        phi_8923_ = (-1f >= _e2449_);
                    }
                    let _e2464_ = phi_8923_;
                    let _e2465_ = select(_e2449_, -1f, _e2464_);
                    if (_e2465_ != _e2465_) {
                        phi_8983_ = true;
                    } else {
                        phi_8983_ = (1f <= _e2465_);
                    }
                    let _e2469_ = phi_8983_;
                    let _e2477_ = select(0f, _e2345_, (bitcast<f32>((bitcast<u32>(_e2345_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                    if (_e2477_ != _e2477_) {
                        phi_9163_ = true;
                    } else {
                        phi_9163_ = (-4096f >= _e2477_);
                    }
                    let _e2481_ = phi_9163_;
                    let _e2482_ = select(_e2477_, -4096f, _e2481_);
                    if (_e2482_ != _e2482_) {
                        phi_9223_ = true;
                    } else {
                        phi_9223_ = (4096f <= _e2482_);
                    }
                    let _e2486_ = phi_9223_;
                    let _e2487_ = select(_e2482_, 4096f, _e2486_);
                    let _e2492_ = select(0f, _e2320_, (bitcast<f32>((bitcast<u32>(_e2320_) & 2147483647u)) <= 340282350000000000000000000000000000000f));
                    if (_e2492_ != _e2492_) {
                        phi_9283_ = true;
                    } else {
                        phi_9283_ = (-4096f >= _e2492_);
                    }
                    let _e2496_ = phi_9283_;
                    let _e2497_ = select(_e2492_, -4096f, _e2496_);
                    if (_e2497_ != _e2497_) {
                        phi_9343_ = true;
                    } else {
                        phi_9343_ = (4096f <= _e2497_);
                    }
                    let _e2501_ = phi_9343_;
                    let _e2502_ = select(_e2497_, 4096f, _e2501_);
                    let _e2505_ = (1f + (_e2502_ * _e2502_));
                    let _e2506_ = (1f + (_e2487_ * _e2487_));
                    if (_e2505_ != _e2505_) {
                        phi_9403_ = true;
                    } else {
                        phi_9403_ = (0.000000000001f >= _e2505_);
                    }
                    let _e2510_ = phi_9403_;
                    let _e2511_ = select(_e2505_, 0.000000000001f, _e2510_);
                    let _e2512_ = (_e2511_ * 0.5f);
                    let _e2517_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2511_) >> bitcast<u32>(1i))));
                    let _e2521_ = (_e2517_ * (1.5f - (_e2512_ * (_e2517_ * _e2517_))));
                    let _e2525_ = (_e2521_ * (1.5f - (_e2512_ * (_e2521_ * _e2521_))));
                    let _e2529_ = (_e2525_ * (1.5f - (_e2512_ * (_e2525_ * _e2525_))));
                    if (_e2506_ != _e2506_) {
                        phi_9463_ = true;
                    } else {
                        phi_9463_ = (0.000000000001f >= _e2506_);
                    }
                    let _e2533_ = phi_9463_;
                    let _e2534_ = select(_e2506_, 0.000000000001f, _e2533_);
                    let _e2535_ = (_e2534_ * 0.5f);
                    let _e2540_ = bitcast<f32>((1597463007u - (bitcast<u32>(_e2534_) >> bitcast<u32>(1i))));
                    let _e2544_ = (_e2540_ * (1.5f - (_e2535_ * (_e2540_ * _e2540_))));
                    let _e2548_ = (_e2544_ * (1.5f - (_e2535_ * (_e2544_ * _e2544_))));
                    let _e2552_ = (_e2548_ * (1.5f - (_e2535_ * (_e2548_ * _e2548_))));
                    let _e2555_ = ((_e2505_ * _e2529_) + (_e2506_ * _e2552_));
                    let _e2558_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2555_)));
                    let _e2562_ = (_e2558_ + (_e2558_ * (1f - (_e2555_ * _e2558_))));
                    let _e2566_ = (_e2562_ + (_e2562_ * (1f - (_e2555_ * _e2562_))));
                    let _e2576_ = (((_e2502_ + _e2487_) * (_e2566_ + (_e2566_ * (1f - (_e2555_ * _e2566_))))) * (1f + (0.5f * (_e2529_ * _e2552_))));
                    let _e2579_ = bitcast<f32>((bitcast<u32>(_e2487_) & 2147483647u));
                    let _e2582_ = bitcast<f32>((bitcast<u32>(_e2502_) & 2147483647u));
                    if (_e2579_ != _e2579_) {
                        phi_9523_ = true;
                    } else {
                        phi_9523_ = (_e2582_ >= _e2579_);
                    }
                    let _e2586_ = phi_9523_;
                    if (_e2576_ != _e2576_) {
                        phi_9583_ = true;
                    } else {
                        phi_9583_ = (-1f >= _e2576_);
                    }
                    let _e2591_ = phi_9583_;
                    let _e2592_ = select(_e2576_, -1f, _e2591_);
                    if (_e2592_ != _e2592_) {
                        phi_9643_ = true;
                    } else {
                        phi_9643_ = (1f <= _e2592_);
                    }
                    let _e2596_ = phi_9643_;
                    if _e155_ {
                        phi_6725_ = (_e198_ + select(select(_e2592_, 1f, _e2596_), 0f, (select(_e2579_, _e2582_, _e2586_) <= 0f)));
                        phi_6726_ = (_e200_ + select(select(_e2465_, 1f, _e2469_), 0f, (select(_e2452_, _e2455_, _e2459_) <= 0f)));
                    } else {
                        phi_6725_ = _e198_;
                        phi_6726_ = _e200_;
                    }
                    let _e2603_ = phi_6725_;
                    let _e2605_ = phi_6726_;
                    workgroupBarrier();
                    phi_10498_ = _e2270_;
                    phi_303_ = _e2603_;
                    phi_305_ = _e2605_;
                } else {
                    phi_10498_ = _e194_;
                    phi_303_ = f32();
                    phi_305_ = f32();
                }
                let _e2607_ = phi_10498_;
                let _e2609_ = phi_303_;
                let _e2611_ = phi_305_;
                phi_10137_ = _e2607_;
                phi_299_ = _e213_;
                phi_302_ = _e2609_;
                phi_304_ = _e2611_;
                phi_10497_ = _e2607_;
                if !(_e219_) {
                    break;
                }
            }
            let _e2614_ = phi_10497_;
            if _e2614_ {
                break;
            }
            if _e155_ {
                if (_e114_ == 0u) {
                    phi_6740_ = 0u;
                } else {
                    let _e2616_ = (_e114_ - 1u);
                    phi_6740_ = select(_e2616_, _e157_, (_e157_ < _e2616_));
                }
                let _e2620_ = phi_6740_;
                if (_e2620_ < _e114_) {
                } else {
                    break;
                }
                let _e2625_ = target_audio.member[_e2620_].x;
                let _e2629_ = target_audio.member[_e2620_].y;
                let _e2630_ = bitcast<u32>(_e2625_);
                let _e2631_ = (_e2630_ & 2139095040u);
                if (_e2631_ == 2139095040u) {
                    phi_6763_ = true;
                } else {
                    phi_6763_ = (_e2631_ == 0u);
                }
                let _e2635_ = phi_6763_;
                let _e2638_ = bitcast<u32>(_e2629_);
                let _e2639_ = (_e2638_ & 2139095040u);
                if (_e2639_ == 2139095040u) {
                    phi_6779_ = true;
                } else {
                    phi_6779_ = (_e2639_ == 0u);
                }
                let _e2643_ = phi_6779_;
                phi_6787_ = vec2<f32>(bitcast<f32>(select(_e2630_, 0u, _e2635_)), bitcast<f32>(select(_e2638_, 0u, _e2643_)));
            } else {
                phi_6787_ = vec2<f32>(0f, 0f);
            }
            let _e2648_ = phi_6787_;
            if _e155_ {
                let _e2651_ = local;
                phi_6793_ = (_e2651_ - _e2648_.x);
            } else {
                phi_6793_ = 0f;
            }
            let _e2654_ = phi_6793_;
            if _e155_ {
                let _e2657_ = local_1_;
                phi_6799_ = (_e2657_ - _e2648_.y);
            } else {
                phi_6799_ = 0f;
            }
            let _e2660_ = phi_6799_;
            if _e155_ {
                let _e2664_ = bitcast<u32>(((_e2654_ * _e2654_) + (_e2660_ * _e2660_)));
                let _e2665_ = (_e2664_ & 2139095040u);
                if (_e2665_ == 2139095040u) {
                    phi_6816_ = true;
                } else {
                    phi_6816_ = (_e2665_ == 0u);
                }
                let _e2669_ = phi_6816_;
                phi_6822_ = bitcast<f32>(select(_e2664_, 0u, _e2669_));
            } else {
                phi_6822_ = 0f;
            }
            let _e2673_ = phi_6822_;
            if _e155_ {
                let _e2679_ = bitcast<u32>(((_e2648_.x * _e2648_.x) + (_e2648_.y * _e2648_.y)));
                let _e2680_ = (_e2679_ & 2139095040u);
                if (_e2680_ == 2139095040u) {
                    phi_6843_ = true;
                } else {
                    phi_6843_ = (_e2680_ == 0u);
                }
                let _e2684_ = phi_6843_;
                phi_6849_ = bitcast<f32>(select(_e2679_, 0u, _e2684_));
            } else {
                phi_6849_ = 0f;
            }
            let _e2688_ = phi_6849_;
            let _e2689_ = bitcast<u32>(_e2673_);
            let _e2690_ = (_e2689_ & 2139095040u);
            if (_e2690_ == 2139095040u) {
                phi_6860_ = true;
            } else {
                phi_6860_ = (_e2690_ == 0u);
            }
            let _e2694_ = phi_6860_;
            let _e2697_ = bitcast<u32>(_e2688_);
            let _e2698_ = (_e2697_ & 2139095040u);
            if (_e2698_ == 2139095040u) {
                phi_6876_ = true;
            } else {
                phi_6876_ = (_e2698_ == 0u);
            }
            let _e2702_ = phi_6876_;
            let _e2706_ = select(255u, _e110_, (_e110_ < 255u));
            let _e2707_ = (_e2706_ < 256u);
            if _e2707_ {
            } else {
                break;
            }
            err_scratch[_e2706_] = bitcast<f32>(select(_e2689_, 0u, _e2694_));
            if _e2707_ {
            } else {
                break;
            }
            tgt_scratch[_e2706_] = bitcast<f32>(select(_e2697_, 0u, _e2702_));
            workgroupBarrier();
            phi_6906_ = 128u;
            loop {
                let _e2711_ = phi_6906_;
                let _e2712_ = (_e2711_ > 0u);
                if _e2712_ {
                    if (_e110_ < _e2711_) {
                        let _e2714_ = (_e110_ + _e2711_);
                        let _e2715_ = (_e2714_ < 256u);
                        if _e2715_ {
                        } else {
                            phi_10729_ = true;
                            break;
                        }
                        let _e2717_ = err_scratch[_e2714_];
                        let _e2718_ = (_e110_ < 256u);
                        if _e2718_ {
                        } else {
                            phi_10729_ = true;
                            break;
                        }
                        let _e2720_ = err_scratch[_e110_];
                        err_scratch[_e110_] = (_e2720_ + _e2717_);
                        if _e2715_ {
                        } else {
                            phi_10729_ = true;
                            break;
                        }
                        let _e2723_ = tgt_scratch[_e2714_];
                        if _e2718_ {
                        } else {
                            phi_10729_ = true;
                            break;
                        }
                        let _e2725_ = tgt_scratch[_e110_];
                        tgt_scratch[_e110_] = (_e2725_ + _e2723_);
                    }
                    workgroupBarrier();
                    phi_6907_ = (_e2711_ >> bitcast<u32>(1i));
                } else {
                    phi_6907_ = u32();
                }
                let _e2730_ = phi_6907_;
                phi_6906_ = _e2730_;
                phi_10729_ = _e2614_;
                if !(_e2712_) {
                    break;
                }
            }
            let _e2733_ = phi_10729_;
            if _e2733_ {
                break;
            }
            let _e2735_ = err_scratch[0];
            let _e2736_ = bitcast<u32>(_e2735_);
            let _e2737_ = (_e2736_ & 2139095040u);
            if (_e2737_ == 2139095040u) {
                phi_6967_ = true;
            } else {
                phi_6967_ = (_e2737_ == 0u);
            }
            let _e2741_ = phi_6967_;
            let _e2745_ = tgt_scratch[0];
            let _e2746_ = bitcast<u32>(_e2745_);
            let _e2747_ = (_e2746_ & 2139095040u);
            if (_e2747_ == 2139095040u) {
                phi_6985_ = true;
            } else {
                phi_6985_ = (_e2747_ == 0u);
            }
            let _e2751_ = phi_6985_;
            workgroupBarrier();
            if (_e110_ == 0u) {
                if (_e109_.x < _e126_) {
                    if (_e109_.y < _e146_) {
                        if (_e109_.z < select(1u, _e137_, (1u < _e137_))) {
                            let _e2760_ = uniforms.member.member_5_;
                            if ((bitcast<u32>(_e2760_) & 2139095040u) != 2139095040u) {
                                let _e2764_ = (_e2760_ > 0.000000000001f);
                                phi_7025_ = select(f32(), _e2760_, _e2764_);
                                phi_7026_ = select(true, false, _e2764_);
                            } else {
                                phi_7025_ = f32();
                                phi_7026_ = true;
                            }
                            let _e2768_ = phi_7025_;
                            let _e2770_ = phi_7026_;
                            let _e2772_ = (bitcast<f32>(select(_e2746_, 0u, _e2751_)) + select(_e2768_, 0.000000000001f, _e2770_));
                            if ((bitcast<u32>(_e2772_) & 2139095040u) != 2139095040u) {
                                let _e2776_ = (_e2772_ <= 0f);
                                if _e2776_ {
                                    phi_7124_ = f32();
                                } else {
                                    if (_e2772_ < 0.00001f) {
                                        let _e2808_ = (select(0.000000000000000000000001f, _e2772_, (_e2772_ > 0.000000000000000000000001f)) * 18446744000000000000f);
                                        if (_e2808_ != _e2808_) {
                                            phi_9883_ = true;
                                        } else {
                                            phi_9883_ = (0.000001f >= _e2808_);
                                        }
                                        let _e2812_ = phi_9883_;
                                        let _e2813_ = select(_e2808_, 0.000001f, _e2812_);
                                        let _e2816_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2813_)));
                                        let _e2820_ = (_e2816_ + (_e2816_ * (1f - (_e2813_ * _e2816_))));
                                        let _e2824_ = (_e2820_ + (_e2820_ * (1f - (_e2813_ * _e2820_))));
                                        let _e2830_ = bitcast<u32>(((_e2824_ + (_e2824_ * (1f - (_e2813_ * _e2824_)))) * 18446744000000000000f));
                                        let _e2831_ = (_e2830_ & 2139095040u);
                                        if (_e2831_ == 2139095040u) {
                                            phi_7082_ = true;
                                        } else {
                                            phi_7082_ = (_e2831_ == 0u);
                                        }
                                        let _e2835_ = phi_7082_;
                                        phi_7123_ = bitcast<f32>(select(_e2830_, 0u, _e2835_));
                                    } else {
                                        if (_e2772_ != _e2772_) {
                                            phi_9823_ = true;
                                        } else {
                                            phi_9823_ = (0.000001f >= _e2772_);
                                        }
                                        let _e2781_ = phi_9823_;
                                        let _e2782_ = select(_e2772_, 0.000001f, _e2781_);
                                        let _e2785_ = bitcast<f32>((2129859011u - bitcast<u32>(_e2782_)));
                                        let _e2789_ = (_e2785_ + (_e2785_ * (1f - (_e2782_ * _e2785_))));
                                        let _e2793_ = (_e2789_ + (_e2789_ * (1f - (_e2782_ * _e2789_))));
                                        let _e2798_ = bitcast<u32>((_e2793_ + (_e2793_ * (1f - (_e2782_ * _e2793_)))));
                                        let _e2799_ = (_e2798_ & 2139095040u);
                                        if (_e2799_ == 2139095040u) {
                                            phi_7117_ = true;
                                        } else {
                                            phi_7117_ = (_e2799_ == 0u);
                                        }
                                        let _e2803_ = phi_7117_;
                                        phi_7123_ = bitcast<f32>(select(_e2798_, 0u, _e2803_));
                                    }
                                    let _e2839_ = phi_7123_;
                                    phi_7124_ = _e2839_;
                                }
                                let _e2841_ = phi_7124_;
                                phi_7125_ = _e2841_;
                                phi_7126_ = _e2776_;
                            } else {
                                phi_7125_ = f32();
                                phi_7126_ = true;
                            }
                            let _e2843_ = phi_7125_;
                            let _e2845_ = phi_7126_;
                            let _e2848_ = bitcast<u32>((bitcast<f32>(select(_e2736_, 0u, _e2741_)) * select(_e2843_, 0f, _e2845_)));
                            let _e2849_ = (_e2848_ & 2139095040u);
                            if (_e2849_ == 2139095040u) {
                                phi_7142_ = true;
                            } else {
                                phi_7142_ = (_e2849_ == 0u);
                            }
                            let _e2853_ = phi_7142_;
                            let _e2859_ = ((((_e109_.z * _e126_) + _e109_.x) * _e146_) + _e109_.y);
                            if (_e118_ == 0u) {
                                phi_7162_ = 0u;
                            } else {
                                let _e2861_ = (_e118_ - 1u);
                                phi_7162_ = select(_e2861_, _e2859_, (_e2859_ < _e2861_));
                            }
                            let _e2865_ = phi_7162_;
                            if (_e2865_ < _e118_) {
                            } else {
                                break;
                            }
                            seed_losses.member[_e2865_] = bitcast<f32>(select(_e2848_, 0u, _e2853_));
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
fn prescreen_population(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    wg_id_1_ = wg_id;
    lid_1_ = lid;
    function_();
    return;
}
