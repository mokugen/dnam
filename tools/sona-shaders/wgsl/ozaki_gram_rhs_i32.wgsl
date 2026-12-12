struct type_6_ {
    member: array<f32>,
}

struct type_12_ {
    member: u32,
    member_1_: u32,
}

struct type_13_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: u32,
    member_5_: u32,
    member_6_: u32,
    member_7_: u32,
}

struct type_14_ {
    member: type_13_,
}

struct type_16_ {
    member: f32,
    member_1_: f32,
}

struct type_19_ {
    member: array<vec2<f32>>,
}

struct type_22_ {
    member: array<i32>,
}

struct type_28_ {
    member: u32,
    member_1_: u32,
    member_2_: u32,
    member_3_: u32,
    member_4_: bool,
    member_5_: bool,
}

var<private> wg_id_1_: vec3<u32>;
var<private> lid_1_: u32;
@group(0) @binding(0) 
var<uniform> uniforms: type_14_;
@group(0) @binding(1) 
var<storage> features: type_6_;
@group(0) @binding(2) 
var<storage> targets: type_6_;
@group(0) @binding(3) 
var<storage> col_scales: type_19_;
@group(0) @binding(4) 
var<storage, read_write> ozaki_buckets: type_22_;
var<workgroup> reduce_i32_: array<i32, 1024>;

fn function_() {
    var local: array<i32, 4>;
    var phi_237_: u32;
    var phi_240_: u32;
    var phi_258_: u32;
    var phi_238_: u32;
    var phi_241_: u32;
    var local_1_: u32;
    var local_2_: u32;
    var local_3_: u32;
    var phi_264_: type_28_;
    var phi_265_: type_28_;
    var phi_266_: bool;
    var phi_271_: type_28_;
    var phi_190_: u32;
    var phi_193_: u32;
    var phi_215_: u32;
    var phi_191_: u32;
    var phi_194_: u32;
    var local_4_: u32;
    var local_5_: u32;
    var local_6_: u32;
    var local_7_: u32;
    var phi_272_: type_28_;
    var phi_273_: type_28_;
    var phi_274_: bool;
    var phi_278_: type_28_;
    var phi_279_: type_28_;
    var phi_1333_: u32;
    var phi_1336_: type_12_;
    var phi_1338_: type_12_;
    var phi_1363_: u32;
    var phi_1382_: u32;
    var phi_1401_: u32;
    var phi_1420_: u32;
    var phi_1439_: u32;
    var phi_1578_: type_12_;
    var phi_1579_: type_12_;
    var phi_1334_: u32;
    var phi_1337_: type_12_;
    var phi_1339_: type_12_;
    var phi_2002_: bool;
    var local_8_: type_12_;
    var local_9_: type_12_;
    var local_10_: type_12_;
    var local_11_: type_12_;
    var phi_1618_: u32;
    var phi_1619_: u32;
    var phi_2036_: bool;
    var phi_1791_: u32;
    var phi_1811_: u32;
    var phi_1831_: u32;
    var phi_1851_: u32;
    var phi_1872_: type_12_;
    var phi_1873_: type_12_;
    var phi_1885_: u32;
    var phi_1905_: u32;
    var phi_1925_: u32;
    var phi_1945_: u32;
    var phi_298_: u32;
    var phi_320_: u32;
    var phi_362_: bool;
    var phi_363_: bool;
    var phi_364_: f32;
    var phi_366_: bool;
    var phi_367_: f32;
    var phi_368_: bool;
    var phi_369_: bool;
    var phi_376_: f32;
    var phi_1982_: bool;
    var phi_413_: u32;
    var phi_420_: type_16_;
    var phi_421_: type_16_;
    var phi_422_: bool;
    var phi_423_: type_16_;
    var phi_424_: bool;
    var phi_429_: type_16_;
    var phi_431_: f32;
    var phi_463_: bool;
    var phi_464_: bool;
    var phi_465_: f32;
    var phi_467_: bool;
    var phi_468_: f32;
    var phi_469_: bool;
    var phi_470_: bool;
    var phi_477_: f32;
    var phi_1997_: bool;
    var phi_514_: u32;
    var phi_521_: type_16_;
    var phi_522_: type_16_;
    var phi_523_: bool;
    var phi_524_: type_16_;
    var phi_525_: bool;
    var phi_530_: type_16_;
    var phi_532_: f32;
    var phi_539_: bool;
    var phi_542_: type_12_;
    var phi_545_: array<i32, 6>;
    var phi_543_: type_12_;
    var phi_568_: type_12_;
    var phi_603_: u32;
    var phi_649_: u32;
    var phi_628_: u32;
    var phi_657_: f32;
    var phi_732_: i32;
    var phi_762_: i32;
    var phi_792_: i32;
    var phi_795_: array<i32, 3>;
    var phi_796_: array<i32, 3>;
    var phi_798_: array<i32, 3>;
    var phi_799_: bool;
    var phi_804_: array<i32, 3>;
    var phi_879_: i32;
    var phi_909_: i32;
    var phi_939_: i32;
    var phi_942_: array<i32, 3>;
    var phi_943_: array<i32, 3>;
    var phi_945_: array<i32, 3>;
    var phi_946_: bool;
    var phi_951_: array<i32, 3>;
    var phi_998_: array<i32, 6>;
    var phi_999_: array<i32, 6>;
    var phi_1000_: array<i32, 6>;
    var phi_546_: array<i32, 6>;
    var phi_2040_: bool;
    var local_12_: array<i32, 6>;
    var local_13_: array<i32, 6>;
    var local_14_: array<i32, 6>;
    var local_15_: array<i32, 6>;
    var phi_1013_: type_12_;
    var phi_1014_: type_12_;
    var phi_1037_: type_12_;
    var phi_2123_: bool;
    var phi_2133_: bool;
    var phi_1072_: u32;
    var phi_1087_: type_12_;
    var phi_1088_: type_12_;
    var phi_1111_: type_12_;
    var phi_2129_: bool;
    var phi_2136_: bool;
    var phi_2135_: bool;
    var phi_1073_: u32;
    var phi_2134_: bool;
    var local_16_: array<i32, 6>;
    var phi_1173_: u32;
    var phi_1174_: u32;
    var phi_2137_: bool;
    var phi_1232_: u32;
    var phi_1250_: u32;
    var phi_1268_: u32;
    var phi_1286_: u32;
    var phi_1304_: u32;
    var phi_1322_: u32;

    switch bitcast<i32>(0u) {
        default: {
            let _e69_ = wg_id_1_;
            let _e70_ = lid_1_;
            let _e72_ = arrayLength((&features.member));
            let _e74_ = arrayLength((&targets.member));
            let _e76_ = arrayLength((&col_scales.member));
            let _e78_ = arrayLength((&ozaki_buckets.member));
            let _e79_ = (_e70_ & 255u);
            let _e82_ = uniforms.member.member_5_;
            let _e88_ = ((_e69_.y * select(256u, _e82_, (_e82_ > 0u))) + _e69_.x);
            let _e91_ = uniforms.member.member;
            let _e94_ = uniforms.member.member_1_;
            let _e97_ = uniforms.member.member_2_;
            let _e100_ = uniforms.member.member_3_;
            let _e102_ = select(_e100_, 1024u, (1024u < _e100_));
            let _e105_ = uniforms.member.member_4_;
            let _e107_ = select(1u, _e105_, (1u < _e105_));
            let _e111_ = ((_e94_ * (_e94_ + 1u)) >> bitcast<u32>(1i));
            let _e112_ = (_e94_ * _e97_);
            let _e114_ = ((_e111_ + _e112_) * 4u);
            if (_e94_ == 0u) {
                phi_279_ = type_28_(0u, 0u, 0u, 0u, false, true);
            } else {
                if (_e88_ < _e111_) {
                    phi_190_ = (_e94_ - 1u);
                    phi_193_ = 0u;
                    loop {
                        let _e162_ = phi_190_;
                        let _e164_ = phi_193_;
                        local_4_ = _e164_;
                        local_5_ = _e164_;
                        local_6_ = _e164_;
                        local_7_ = _e164_;
                        let _e165_ = (_e164_ < _e162_);
                        if _e165_ {
                            let _e170_ = (_e164_ + (((_e162_ - _e164_) + 1u) >> bitcast<u32>(1i)));
                            let _e171_ = (_e94_ - _e170_);
                            let _e177_ = ((_e111_ - ((_e171_ * (_e171_ + 1u)) >> bitcast<u32>(1i))) <= _e88_);
                            if _e177_ {
                                phi_215_ = _e162_;
                            } else {
                                phi_215_ = (_e170_ - 1u);
                            }
                            let _e180_ = phi_215_;
                            phi_191_ = _e180_;
                            phi_194_ = select(_e164_, _e170_, _e177_);
                        } else {
                            phi_191_ = u32();
                            phi_194_ = u32();
                        }
                        let _e183_ = phi_191_;
                        let _e185_ = phi_194_;
                        phi_190_ = _e183_;
                        phi_193_ = _e185_;
                        if !(_e165_) {
                            break;
                        }
                    }
                    let _e188_ = local_4_;
                    let _e189_ = (_e94_ - _e188_);
                    let _e197_ = local_5_;
                    let _e198_ = (_e197_ + (_e88_ - (_e111_ - ((_e189_ * (_e189_ + 1u)) >> bitcast<u32>(1i)))));
                    let _e200_ = local_6_;
                    let _e202_ = local_7_;
                    phi_272_ = type_28_(_e200_, _e198_, _e202_, _e198_, true, true);
                    phi_273_ = type_28_();
                    phi_274_ = true;
                } else {
                    let _e117_ = (_e88_ - _e111_);
                    if (_e97_ == 0u) {
                        phi_265_ = type_28_();
                        phi_266_ = true;
                    } else {
                        let _e119_ = (_e117_ >= _e112_);
                        if _e119_ {
                            phi_264_ = type_28_();
                        } else {
                            phi_237_ = (_e94_ - 1u);
                            phi_240_ = 0u;
                            loop {
                                let _e122_ = phi_237_;
                                let _e124_ = phi_240_;
                                local_1_ = _e124_;
                                local_2_ = _e124_;
                                local_3_ = _e124_;
                                let _e125_ = (_e124_ < _e122_);
                                if _e125_ {
                                    let _e130_ = (_e124_ + (((_e122_ - _e124_) + 1u) >> bitcast<u32>(1i)));
                                    let _e132_ = ((_e130_ * _e97_) <= _e117_);
                                    if _e132_ {
                                        phi_258_ = _e122_;
                                    } else {
                                        phi_258_ = (_e130_ - 1u);
                                    }
                                    let _e135_ = phi_258_;
                                    phi_238_ = _e135_;
                                    phi_241_ = select(_e124_, _e130_, _e132_);
                                } else {
                                    phi_238_ = u32();
                                    phi_241_ = u32();
                                }
                                let _e138_ = phi_238_;
                                let _e140_ = phi_241_;
                                phi_237_ = _e138_;
                                phi_240_ = _e140_;
                                if !(_e125_) {
                                    break;
                                }
                            }
                            let _e143_ = local_1_;
                            let _e145_ = (_e117_ - (_e143_ * _e97_));
                            let _e148_ = local_2_;
                            let _e150_ = local_3_;
                            phi_264_ = type_28_(_e148_, _e145_, _e150_, (_e94_ + _e145_), true, false);
                        }
                        let _e153_ = phi_264_;
                        phi_265_ = _e153_;
                        phi_266_ = _e119_;
                    }
                    let _e155_ = phi_265_;
                    let _e157_ = phi_266_;
                    if _e157_ {
                        phi_271_ = type_28_(0u, 0u, 0u, 0u, false, false);
                    } else {
                        phi_271_ = type_28_();
                    }
                    let _e159_ = phi_271_;
                    phi_272_ = _e159_;
                    phi_273_ = _e155_;
                    phi_274_ = _e157_;
                }
                let _e205_ = phi_272_;
                let _e207_ = phi_273_;
                let _e209_ = phi_274_;
                if _e209_ {
                    phi_278_ = _e205_;
                } else {
                    phi_278_ = _e207_;
                }
                let _e211_ = phi_278_;
                phi_279_ = _e211_;
            }
            let _e213_ = phi_279_;
            let _e216_ = uniforms.member.member_6_;
            if (_e216_ == 0u) {
                let _e574_ = (_e76_ == 0u);
                if _e574_ {
                    phi_298_ = 0u;
                } else {
                    let _e575_ = (_e76_ - 1u);
                    phi_298_ = select(_e575_, _e213_.member_2_, (_e213_.member_2_ < _e575_));
                }
                let _e579_ = phi_298_;
                if (_e579_ < _e76_) {
                } else {
                    break;
                }
                let _e584_ = col_scales.member[_e579_].x;
                let _e588_ = col_scales.member[_e579_].y;
                if _e574_ {
                    phi_320_ = 0u;
                } else {
                    let _e590_ = (_e76_ - 1u);
                    phi_320_ = select(_e590_, _e213_.member_3_, (_e213_.member_3_ < _e590_));
                }
                let _e594_ = phi_320_;
                if (_e594_ < _e76_) {
                } else {
                    break;
                }
                let _e599_ = col_scales.member[_e594_].x;
                let _e603_ = col_scales.member[_e594_].y;
                let _e604_ = bitcast<u32>(_e588_);
                let _e607_ = ((_e604_ >> bitcast<u32>(23u)) & 255u);
                if ((_e604_ & 2155872255u) == 0u) {
                    let _e610_ = (_e607_ > 0u);
                    if _e610_ {
                        let _e612_ = bitcast<u32>(_e584_);
                        let _e614_ = bitcast<f32>((_e612_ & 2147483647u));
                        if (_e607_ < 255u) {
                            if ((_e612_ & 2139095040u) != 2139095040u) {
                                phi_362_ = select(true, false, ((_e614_ * _e588_) <= 1f));
                            } else {
                                phi_362_ = true;
                            }
                            let _e621_ = phi_362_;
                            phi_363_ = _e621_;
                        } else {
                            phi_363_ = true;
                        }
                        let _e623_ = phi_363_;
                        phi_364_ = _e614_;
                        phi_366_ = _e623_;
                    } else {
                        phi_364_ = f32();
                        phi_366_ = false;
                    }
                    let _e625_ = phi_364_;
                    let _e627_ = phi_366_;
                    phi_367_ = _e625_;
                    phi_368_ = select(true, false, _e610_);
                    phi_369_ = _e627_;
                } else {
                    phi_367_ = f32();
                    phi_368_ = true;
                    phi_369_ = false;
                }
                let _e630_ = phi_367_;
                let _e632_ = phi_368_;
                let _e634_ = phi_369_;
                if _e632_ {
                    phi_376_ = bitcast<f32>((bitcast<u32>(_e584_) & 2147483647u));
                } else {
                    phi_376_ = _e630_;
                }
                let _e639_ = phi_376_;
                if select(_e634_, true, _e632_) {
                    let _e641_ = bitcast<u32>(_e639_);
                    if ((_e641_ & 2147483648u) == 0u) {
                        if (_e641_ == 0u) {
                            phi_421_ = type_16_();
                            phi_422_ = true;
                        } else {
                            let _e645_ = (_e641_ >= 2139095040u);
                            if _e645_ {
                                phi_420_ = type_16_();
                            } else {
                                if (_e639_ != _e639_) {
                                    phi_1982_ = true;
                                } else {
                                    phi_1982_ = (85070590000000000000000000000000000000f <= _e639_);
                                }
                                let _e649_ = phi_1982_;
                                let _e655_ = (((bitcast<u32>(select(_e639_, 85070590000000000000000000000000000000f, _e649_)) + 8388607u) & 2139095040u) >> bitcast<u32>(23u));
                                if (_e655_ < 1u) {
                                    phi_413_ = 1u;
                                } else {
                                    phi_413_ = select(_e655_, 253u, (_e655_ > 253u));
                                }
                                let _e660_ = phi_413_;
                                phi_420_ = type_16_(bitcast<f32>((_e660_ << bitcast<u32>(23u))), bitcast<f32>(((254u - _e660_) << bitcast<u32>(23u))));
                            }
                            let _e670_ = phi_420_;
                            phi_421_ = _e670_;
                            phi_422_ = _e645_;
                        }
                        let _e672_ = phi_421_;
                        let _e674_ = phi_422_;
                        phi_423_ = _e672_;
                        phi_424_ = _e674_;
                    } else {
                        phi_423_ = type_16_();
                        phi_424_ = true;
                    }
                    let _e676_ = phi_423_;
                    let _e678_ = phi_424_;
                    if _e678_ {
                        phi_429_ = type_16_(1f, 1f);
                    } else {
                        phi_429_ = _e676_;
                    }
                    let _e680_ = phi_429_;
                    phi_431_ = _e680_.member_1_;
                } else {
                    phi_431_ = _e588_;
                }
                let _e683_ = phi_431_;
                let _e684_ = bitcast<u32>(_e603_);
                let _e687_ = ((_e684_ >> bitcast<u32>(23u)) & 255u);
                if ((_e684_ & 2155872255u) == 0u) {
                    let _e690_ = (_e687_ > 0u);
                    if _e690_ {
                        let _e692_ = bitcast<u32>(_e599_);
                        let _e694_ = bitcast<f32>((_e692_ & 2147483647u));
                        if (_e687_ < 255u) {
                            if ((_e692_ & 2139095040u) != 2139095040u) {
                                phi_463_ = select(true, false, ((_e694_ * _e603_) <= 1f));
                            } else {
                                phi_463_ = true;
                            }
                            let _e701_ = phi_463_;
                            phi_464_ = _e701_;
                        } else {
                            phi_464_ = true;
                        }
                        let _e703_ = phi_464_;
                        phi_465_ = _e694_;
                        phi_467_ = _e703_;
                    } else {
                        phi_465_ = f32();
                        phi_467_ = false;
                    }
                    let _e705_ = phi_465_;
                    let _e707_ = phi_467_;
                    phi_468_ = _e705_;
                    phi_469_ = select(true, false, _e690_);
                    phi_470_ = _e707_;
                } else {
                    phi_468_ = f32();
                    phi_469_ = true;
                    phi_470_ = false;
                }
                let _e710_ = phi_468_;
                let _e712_ = phi_469_;
                let _e714_ = phi_470_;
                if _e712_ {
                    phi_477_ = bitcast<f32>((bitcast<u32>(_e599_) & 2147483647u));
                } else {
                    phi_477_ = _e710_;
                }
                let _e719_ = phi_477_;
                if select(_e714_, true, _e712_) {
                    let _e721_ = bitcast<u32>(_e719_);
                    if ((_e721_ & 2147483648u) == 0u) {
                        if (_e721_ == 0u) {
                            phi_522_ = type_16_();
                            phi_523_ = true;
                        } else {
                            let _e725_ = (_e721_ >= 2139095040u);
                            if _e725_ {
                                phi_521_ = type_16_();
                            } else {
                                if (_e719_ != _e719_) {
                                    phi_1997_ = true;
                                } else {
                                    phi_1997_ = (85070590000000000000000000000000000000f <= _e719_);
                                }
                                let _e729_ = phi_1997_;
                                let _e735_ = (((bitcast<u32>(select(_e719_, 85070590000000000000000000000000000000f, _e729_)) + 8388607u) & 2139095040u) >> bitcast<u32>(23u));
                                if (_e735_ < 1u) {
                                    phi_514_ = 1u;
                                } else {
                                    phi_514_ = select(_e735_, 253u, (_e735_ > 253u));
                                }
                                let _e740_ = phi_514_;
                                phi_521_ = type_16_(bitcast<f32>((_e740_ << bitcast<u32>(23u))), bitcast<f32>(((254u - _e740_) << bitcast<u32>(23u))));
                            }
                            let _e750_ = phi_521_;
                            phi_522_ = _e750_;
                            phi_523_ = _e725_;
                        }
                        let _e752_ = phi_522_;
                        let _e754_ = phi_523_;
                        phi_524_ = _e752_;
                        phi_525_ = _e754_;
                    } else {
                        phi_524_ = type_16_();
                        phi_525_ = true;
                    }
                    let _e756_ = phi_524_;
                    let _e758_ = phi_525_;
                    if _e758_ {
                        phi_530_ = type_16_(1f, 1f);
                    } else {
                        phi_530_ = _e756_;
                    }
                    let _e760_ = phi_530_;
                    phi_532_ = _e760_.member_1_;
                } else {
                    phi_532_ = _e603_;
                }
                let _e763_ = phi_532_;
                if _e213_.member_4_ {
                    phi_539_ = (_e69_.z < _e107_);
                } else {
                    phi_539_ = false;
                }
                let _e768_ = phi_539_;
                phi_542_ = type_12_(0u, 4u);
                phi_545_ = array<i32, 6>(0i, 0i, 0i, 0i, 0i, 0i);
                loop {
                    let _e770_ = phi_542_;
                    let _e772_ = phi_545_;
                    local_12_ = _e772_;
                    local_13_ = _e772_;
                    local_14_ = _e772_;
                    local_15_ = _e772_;
                    local_16_ = _e772_;
                    if (_e770_.member < _e770_.member_1_) {
                        phi_543_ = type_12_((_e770_.member + 1u), _e770_.member_1_);
                        phi_568_ = type_12_(1u, _e770_.member);
                    } else {
                        phi_543_ = _e770_;
                        phi_568_ = type_12_(0u, u32());
                    }
                    let _e785_ = phi_543_;
                    let _e787_ = phi_568_;
                    let _e791_ = (bitcast<i32>(_e787_.member) != 0i);
                    if _e791_ {
                        let _e793_ = ((_e787_.member_1_ * 256u) + _e79_);
                        let _e794_ = ((_e69_.z * _e102_) + _e793_);
                        if _e768_ {
                            if (_e793_ < _e102_) {
                                if (_e794_ < _e91_) {
                                    let _e799_ = ((_e213_.member * _e91_) + _e794_);
                                    let _e800_ = (_e72_ == 0u);
                                    if _e800_ {
                                        phi_603_ = 0u;
                                    } else {
                                        let _e801_ = (_e72_ - 1u);
                                        phi_603_ = select(_e801_, _e799_, (_e799_ < _e801_));
                                    }
                                    let _e805_ = phi_603_;
                                    if (_e805_ < _e72_) {
                                    } else {
                                        phi_2040_ = true;
                                        break;
                                    }
                                    let _e809_ = features.member[_e805_];
                                    if _e213_.member_5_ {
                                        let _e826_ = ((_e213_.member_1_ * _e91_) + _e794_);
                                        if _e800_ {
                                            phi_628_ = 0u;
                                        } else {
                                            let _e827_ = (_e72_ - 1u);
                                            phi_628_ = select(_e827_, _e826_, (_e826_ < _e827_));
                                        }
                                        let _e831_ = phi_628_;
                                        if (_e831_ < _e72_) {
                                        } else {
                                            phi_2040_ = true;
                                            break;
                                        }
                                        let _e835_ = features.member[_e831_];
                                        phi_657_ = _e835_;
                                    } else {
                                        let _e813_ = ((_e213_.member_1_ * _e91_) + _e794_);
                                        if (_e74_ == 0u) {
                                            phi_649_ = 0u;
                                        } else {
                                            let _e815_ = (_e74_ - 1u);
                                            phi_649_ = select(_e815_, _e813_, (_e813_ < _e815_));
                                        }
                                        let _e819_ = phi_649_;
                                        if (_e819_ < _e74_) {
                                        } else {
                                            phi_2040_ = true;
                                            break;
                                        }
                                        let _e823_ = targets.member[_e819_];
                                        phi_657_ = _e823_;
                                    }
                                    let _e837_ = phi_657_;
                                    if ((bitcast<u32>(_e809_) & 2139095040u) != 2139095040u) {
                                        let _e843_ = ((bitcast<u32>(_e683_) & 2139095040u) != 2139095040u);
                                        if _e843_ {
                                            let _e845_ = select(_e809_, -85070590000000000000000000000000000000f, (_e809_ < -85070590000000000000000000000000000000f));
                                            let _e848_ = (select(_e845_, 85070590000000000000000000000000000000f, (_e845_ > 85070590000000000000000000000000000000f)) * _e683_);
                                            if ((bitcast<u32>(_e848_) & 2139095040u) != 2139095040u) {
                                                let _e853_ = select(_e848_, -1f, (_e848_ < -1f));
                                                let _e855_ = select(_e853_, 1f, (_e853_ > 1f));
                                                let _e856_ = (_e855_ * 256f);
                                                if ((bitcast<u32>(_e856_) & 2139095040u) != 2139095040u) {
                                                    let _e861_ = select(_e856_, -4194304f, (_e856_ < -4194304f));
                                                    phi_732_ = (bitcast<i32>(bitcast<u32>((select(_e861_, 4194304f, (_e861_ > 4194304f)) + 12582912f))) - 1262485504i);
                                                } else {
                                                    phi_732_ = 0i;
                                                }
                                                let _e869_ = phi_732_;
                                                let _e872_ = (_e855_ - (f32(_e869_) * 0.00390625f));
                                                let _e873_ = (_e872_ * 65536f);
                                                if ((bitcast<u32>(_e873_) & 2139095040u) != 2139095040u) {
                                                    let _e878_ = select(_e873_, -4194304f, (_e873_ < -4194304f));
                                                    phi_762_ = (bitcast<i32>(bitcast<u32>((select(_e878_, 4194304f, (_e878_ > 4194304f)) + 12582912f))) - 1262485504i);
                                                } else {
                                                    phi_762_ = 0i;
                                                }
                                                let _e886_ = phi_762_;
                                                let _e890_ = ((_e872_ - (f32(_e886_) * 0.000015258789f)) * 16777216f);
                                                if ((bitcast<u32>(_e890_) & 2139095040u) != 2139095040u) {
                                                    let _e895_ = select(_e890_, -4194304f, (_e890_ < -4194304f));
                                                    phi_792_ = (bitcast<i32>(bitcast<u32>((select(_e895_, 4194304f, (_e895_ > 4194304f)) + 12582912f))) - 1262485504i);
                                                } else {
                                                    phi_792_ = 0i;
                                                }
                                                let _e903_ = phi_792_;
                                                phi_795_ = array<i32, 3>(_e869_, _e886_, _e903_);
                                            } else {
                                                phi_795_ = array<i32, 3>(0i, 0i, 0i);
                                            }
                                            let _e906_ = phi_795_;
                                            phi_796_ = _e906_;
                                        } else {
                                            phi_796_ = array<i32, 3>();
                                        }
                                        let _e908_ = phi_796_;
                                        phi_798_ = _e908_;
                                        phi_799_ = select(true, false, _e843_);
                                    } else {
                                        phi_798_ = array<i32, 3>();
                                        phi_799_ = true;
                                    }
                                    let _e911_ = phi_798_;
                                    let _e913_ = phi_799_;
                                    if _e913_ {
                                        phi_804_ = array<i32, 3>(0i, 0i, 0i);
                                    } else {
                                        phi_804_ = _e911_;
                                    }
                                    let _e915_ = phi_804_;
                                    if ((bitcast<u32>(_e837_) & 2139095040u) != 2139095040u) {
                                        let _e921_ = ((bitcast<u32>(_e763_) & 2139095040u) != 2139095040u);
                                        if _e921_ {
                                            let _e923_ = select(_e837_, -85070590000000000000000000000000000000f, (_e837_ < -85070590000000000000000000000000000000f));
                                            let _e926_ = (select(_e923_, 85070590000000000000000000000000000000f, (_e923_ > 85070590000000000000000000000000000000f)) * _e763_);
                                            if ((bitcast<u32>(_e926_) & 2139095040u) != 2139095040u) {
                                                let _e931_ = select(_e926_, -1f, (_e926_ < -1f));
                                                let _e933_ = select(_e931_, 1f, (_e931_ > 1f));
                                                let _e934_ = (_e933_ * 256f);
                                                if ((bitcast<u32>(_e934_) & 2139095040u) != 2139095040u) {
                                                    let _e939_ = select(_e934_, -4194304f, (_e934_ < -4194304f));
                                                    phi_879_ = (bitcast<i32>(bitcast<u32>((select(_e939_, 4194304f, (_e939_ > 4194304f)) + 12582912f))) - 1262485504i);
                                                } else {
                                                    phi_879_ = 0i;
                                                }
                                                let _e947_ = phi_879_;
                                                let _e950_ = (_e933_ - (f32(_e947_) * 0.00390625f));
                                                let _e951_ = (_e950_ * 65536f);
                                                if ((bitcast<u32>(_e951_) & 2139095040u) != 2139095040u) {
                                                    let _e956_ = select(_e951_, -4194304f, (_e951_ < -4194304f));
                                                    phi_909_ = (bitcast<i32>(bitcast<u32>((select(_e956_, 4194304f, (_e956_ > 4194304f)) + 12582912f))) - 1262485504i);
                                                } else {
                                                    phi_909_ = 0i;
                                                }
                                                let _e964_ = phi_909_;
                                                let _e968_ = ((_e950_ - (f32(_e964_) * 0.000015258789f)) * 16777216f);
                                                if ((bitcast<u32>(_e968_) & 2139095040u) != 2139095040u) {
                                                    let _e973_ = select(_e968_, -4194304f, (_e968_ < -4194304f));
                                                    phi_939_ = (bitcast<i32>(bitcast<u32>((select(_e973_, 4194304f, (_e973_ > 4194304f)) + 12582912f))) - 1262485504i);
                                                } else {
                                                    phi_939_ = 0i;
                                                }
                                                let _e981_ = phi_939_;
                                                phi_942_ = array<i32, 3>(_e947_, _e964_, _e981_);
                                            } else {
                                                phi_942_ = array<i32, 3>(0i, 0i, 0i);
                                            }
                                            let _e984_ = phi_942_;
                                            phi_943_ = _e984_;
                                        } else {
                                            phi_943_ = array<i32, 3>();
                                        }
                                        let _e986_ = phi_943_;
                                        phi_945_ = _e986_;
                                        phi_946_ = select(true, false, _e921_);
                                    } else {
                                        phi_945_ = array<i32, 3>();
                                        phi_946_ = true;
                                    }
                                    let _e989_ = phi_945_;
                                    let _e991_ = phi_946_;
                                    if _e991_ {
                                        phi_951_ = array<i32, 3>(0i, 0i, 0i);
                                    } else {
                                        phi_951_ = _e989_;
                                    }
                                    let _e993_ = phi_951_;
                                    let _e1005_ = array<i32, 6>((_e772_[0] + (_e915_[0] * _e993_[0])), _e772_[1], _e772_[2], _e772_[3], _e772_[4], _e772_[5]);
                                    let _e1019_ = array<i32, 6>(_e1005_[0], (_e772_[1] + ((_e915_[0] * _e993_[1]) + (_e915_[1] * _e993_[0]))), _e1005_[2], _e1005_[3], _e1005_[4], _e1005_[5]);
                                    let _e1035_ = array<i32, 6>(_e1019_[0], _e1019_[1], (_e772_[2] + (((_e915_[0] * _e993_[2]) + (_e915_[1] * _e993_[1])) + (_e915_[2] * _e993_[0]))), _e1019_[3], _e1019_[4], _e1019_[5]);
                                    let _e1047_ = array<i32, 6>(_e1035_[0], _e1035_[1], _e1035_[2], (_e772_[3] + ((_e915_[1] * _e993_[2]) + (_e915_[2] * _e993_[1]))), _e1035_[4], _e1035_[5]);
                                    phi_998_ = array<i32, 6>(_e1047_[0], _e1047_[1], _e1047_[2], _e1047_[3], (_e772_[4] + (_e915_[2] * _e993_[2])), _e1047_[5]);
                                } else {
                                    phi_998_ = _e772_;
                                }
                                let _e1059_ = phi_998_;
                                phi_999_ = _e1059_;
                            } else {
                                phi_999_ = _e772_;
                            }
                            let _e1061_ = phi_999_;
                            phi_1000_ = _e1061_;
                        } else {
                            phi_1000_ = _e772_;
                        }
                        let _e1063_ = phi_1000_;
                        phi_546_ = _e1063_;
                    } else {
                        phi_546_ = array<i32, 6>();
                    }
                    let _e1065_ = phi_546_;
                    phi_542_ = _e785_;
                    phi_545_ = _e1065_;
                    phi_2040_ = false;
                    if !(_e791_) {
                        break;
                    }
                }
                let _e1068_ = phi_2040_;
                if _e1068_ {
                    break;
                }
                let _e1070_ = local_12_;
                let _e1073_ = local_13_;
                let _e1076_ = local_14_;
                let _e1079_ = local_15_;
                local = array<i32, 4>(_e1070_[0], _e1073_[1], _e1076_[2], _e1079_[3]);
                phi_1013_ = type_12_(0u, 4u);
                loop {
                    let _e1083_ = phi_1013_;
                    if (_e1083_.member < _e1083_.member_1_) {
                        phi_1014_ = type_12_((_e1083_.member + 1u), _e1083_.member_1_);
                        phi_1037_ = type_12_(1u, _e1083_.member);
                    } else {
                        phi_1014_ = _e1083_;
                        phi_1037_ = type_12_(0u, u32());
                    }
                    let _e1096_ = phi_1014_;
                    let _e1098_ = phi_1037_;
                    let _e1102_ = (bitcast<i32>(_e1098_.member) != 0i);
                    if _e1102_ {
                        if (_e1098_.member_1_ < 4u) {
                        } else {
                            phi_2123_ = true;
                            break;
                        }
                        let _e1105_ = local[_e1098_.member_1_];
                        let _e1107_ = ((_e1098_.member_1_ * 256u) + _e79_);
                        let _e1109_ = select(1023u, _e1107_, (_e1107_ < 1023u));
                        if (_e1109_ < 1024u) {
                        } else {
                            phi_2123_ = true;
                            break;
                        }
                        reduce_i32_[_e1109_] = _e1105_;
                    }
                    phi_1013_ = _e1096_;
                    phi_2123_ = _e1068_;
                    if !(_e1102_) {
                        break;
                    }
                }
                let _e1114_ = phi_2123_;
                if _e1114_ {
                    break;
                }
                workgroupBarrier();
                phi_2133_ = _e1114_;
                phi_1072_ = 128u;
                loop {
                    let _e1116_ = phi_2133_;
                    let _e1118_ = phi_1072_;
                    let _e1119_ = (_e1118_ > 0u);
                    if _e1119_ {
                        if (_e79_ < _e1118_) {
                            phi_1087_ = type_12_(0u, 4u);
                            loop {
                                let _e1122_ = phi_1087_;
                                if (_e1122_.member < _e1122_.member_1_) {
                                    phi_1088_ = type_12_((_e1122_.member + 1u), _e1122_.member_1_);
                                    phi_1111_ = type_12_(1u, _e1122_.member);
                                } else {
                                    phi_1088_ = _e1122_;
                                    phi_1111_ = type_12_(0u, u32());
                                }
                                let _e1135_ = phi_1088_;
                                let _e1137_ = phi_1111_;
                                let _e1141_ = (bitcast<i32>(_e1137_.member) != 0i);
                                if _e1141_ {
                                    let _e1143_ = ((_e1137_.member_1_ * 256u) + _e79_);
                                    let _e1144_ = (_e1143_ < 1024u);
                                    if _e1144_ {
                                    } else {
                                        phi_2129_ = true;
                                        break;
                                    }
                                    let _e1146_ = reduce_i32_[_e1143_];
                                    let _e1147_ = (_e1143_ + _e1118_);
                                    if (_e1147_ < 1024u) {
                                    } else {
                                        phi_2129_ = true;
                                        break;
                                    }
                                    let _e1150_ = reduce_i32_[_e1147_];
                                    if _e1144_ {
                                    } else {
                                        phi_2129_ = true;
                                        break;
                                    }
                                    reduce_i32_[_e1143_] = (_e1146_ + _e1150_);
                                }
                                phi_1087_ = _e1135_;
                                phi_2129_ = _e1116_;
                                if !(_e1141_) {
                                    break;
                                }
                            }
                            let _e1154_ = phi_2129_;
                            phi_2134_ = _e1154_;
                            if _e1154_ {
                                break;
                            }
                            phi_2136_ = _e1154_;
                        } else {
                            phi_2136_ = _e1116_;
                        }
                        let _e1156_ = phi_2136_;
                        workgroupBarrier();
                        phi_2135_ = _e1156_;
                        phi_1073_ = (_e1118_ >> bitcast<u32>(1i));
                    } else {
                        phi_2135_ = _e1116_;
                        phi_1073_ = u32();
                    }
                    let _e1160_ = phi_2135_;
                    let _e1162_ = phi_1073_;
                    phi_2133_ = _e1160_;
                    phi_1072_ = _e1162_;
                    phi_2134_ = _e1160_;
                    if !(_e1119_) {
                        break;
                    }
                }
                let _e1165_ = phi_2134_;
                if _e1165_ {
                    break;
                }
                let _e1167_ = reduce_i32_[0];
                let _e1169_ = reduce_i32_[256];
                let _e1171_ = reduce_i32_[512];
                let _e1173_ = reduce_i32_[768];
                workgroupBarrier();
                let _e1175_ = local_16_;
                let _e1178_ = select(1023u, _e79_, (_e79_ < 1023u));
                if (_e1178_ < 1024u) {
                } else {
                    break;
                }
                reduce_i32_[_e1178_] = _e1175_[4];
                workgroupBarrier();
                phi_1173_ = 128u;
                loop {
                    let _e1182_ = phi_1173_;
                    let _e1183_ = (_e1182_ > 0u);
                    if _e1183_ {
                        if (_e79_ < _e1182_) {
                            let _e1185_ = (_e79_ < 1024u);
                            if _e1185_ {
                            } else {
                                phi_2137_ = true;
                                break;
                            }
                            let _e1187_ = reduce_i32_[_e79_];
                            let _e1188_ = (_e79_ + _e1182_);
                            if (_e1188_ < 1024u) {
                            } else {
                                phi_2137_ = true;
                                break;
                            }
                            let _e1191_ = reduce_i32_[_e1188_];
                            if _e1185_ {
                            } else {
                                phi_2137_ = true;
                                break;
                            }
                            reduce_i32_[_e79_] = (_e1187_ + _e1191_);
                        }
                        workgroupBarrier();
                        phi_1174_ = (_e1182_ >> bitcast<u32>(1i));
                    } else {
                        phi_1174_ = u32();
                    }
                    let _e1196_ = phi_1174_;
                    phi_1173_ = _e1196_;
                    phi_2137_ = _e1165_;
                    if !(_e1183_) {
                        break;
                    }
                }
                let _e1199_ = phi_2137_;
                if _e1199_ {
                    break;
                }
                let _e1200_ = reduce_i32_[0];
                workgroupBarrier();
                if (_e79_ == 0u) {
                    if _e768_ {
                        let _e1205_ = (_e114_ + (((_e88_ * _e107_) + _e69_.z) * 6u));
                        let _e1206_ = (_e78_ == 0u);
                        if _e1206_ {
                            phi_1232_ = 0u;
                        } else {
                            let _e1207_ = (_e78_ - 1u);
                            phi_1232_ = select(_e1207_, _e1205_, (_e1205_ < _e1207_));
                        }
                        let _e1211_ = phi_1232_;
                        if (_e1211_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e1211_] = _e1167_;
                        let _e1215_ = (_e1205_ + 1u);
                        if _e1206_ {
                            phi_1250_ = 0u;
                        } else {
                            let _e1216_ = (_e78_ - 1u);
                            phi_1250_ = select(_e1216_, _e1215_, (_e1215_ < _e1216_));
                        }
                        let _e1220_ = phi_1250_;
                        if (_e1220_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e1220_] = _e1169_;
                        let _e1224_ = (_e1205_ + 2u);
                        if _e1206_ {
                            phi_1268_ = 0u;
                        } else {
                            let _e1225_ = (_e78_ - 1u);
                            phi_1268_ = select(_e1225_, _e1224_, (_e1224_ < _e1225_));
                        }
                        let _e1229_ = phi_1268_;
                        if (_e1229_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e1229_] = _e1171_;
                        let _e1233_ = (_e1205_ + 3u);
                        if _e1206_ {
                            phi_1286_ = 0u;
                        } else {
                            let _e1234_ = (_e78_ - 1u);
                            phi_1286_ = select(_e1234_, _e1233_, (_e1233_ < _e1234_));
                        }
                        let _e1238_ = phi_1286_;
                        if (_e1238_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e1238_] = _e1173_;
                        let _e1242_ = (_e1205_ + 4u);
                        if _e1206_ {
                            phi_1304_ = 0u;
                        } else {
                            let _e1243_ = (_e78_ - 1u);
                            phi_1304_ = select(_e1243_, _e1242_, (_e1242_ < _e1243_));
                        }
                        let _e1247_ = phi_1304_;
                        if (_e1247_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e1247_] = _e1200_;
                        let _e1251_ = (_e1205_ + 5u);
                        if _e1206_ {
                            phi_1322_ = 0u;
                        } else {
                            let _e1252_ = (_e78_ - 1u);
                            phi_1322_ = select(_e1252_, _e1251_, (_e1251_ < _e1252_));
                        }
                        let _e1256_ = phi_1322_;
                        if (_e1256_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e1256_] = 0i;
                    }
                }
            } else {
                phi_1333_ = _e79_;
                phi_1336_ = type_12_(0u, 0u);
                phi_1338_ = type_12_(0u, 0u);
                loop {
                    let _e220_ = phi_1333_;
                    let _e222_ = phi_1336_;
                    let _e224_ = phi_1338_;
                    local_8_ = _e224_;
                    local_9_ = _e224_;
                    local_10_ = _e222_;
                    local_11_ = _e222_;
                    let _e225_ = (_e220_ < _e107_);
                    if _e225_ {
                        if _e213_.member_4_ {
                            let _e229_ = (_e114_ + (((_e88_ * _e107_) + _e220_) * 6u));
                            let _e230_ = (_e78_ == 0u);
                            if _e230_ {
                                phi_1363_ = 0u;
                            } else {
                                let _e231_ = (_e78_ - 1u);
                                phi_1363_ = select(_e231_, _e229_, (_e229_ < _e231_));
                            }
                            let _e235_ = phi_1363_;
                            if (_e235_ < _e78_) {
                            } else {
                                phi_2002_ = true;
                                break;
                            }
                            let _e239_ = ozaki_buckets.member[_e235_];
                            let _e240_ = (_e229_ + 1u);
                            if _e230_ {
                                phi_1382_ = 0u;
                            } else {
                                let _e241_ = (_e78_ - 1u);
                                phi_1382_ = select(_e241_, _e240_, (_e240_ < _e241_));
                            }
                            let _e245_ = phi_1382_;
                            if (_e245_ < _e78_) {
                            } else {
                                phi_2002_ = true;
                                break;
                            }
                            let _e249_ = ozaki_buckets.member[_e245_];
                            let _e250_ = (_e229_ + 2u);
                            if _e230_ {
                                phi_1401_ = 0u;
                            } else {
                                let _e251_ = (_e78_ - 1u);
                                phi_1401_ = select(_e251_, _e250_, (_e250_ < _e251_));
                            }
                            let _e255_ = phi_1401_;
                            if (_e255_ < _e78_) {
                            } else {
                                phi_2002_ = true;
                                break;
                            }
                            let _e259_ = ozaki_buckets.member[_e255_];
                            let _e260_ = (_e229_ + 3u);
                            if _e230_ {
                                phi_1420_ = 0u;
                            } else {
                                let _e261_ = (_e78_ - 1u);
                                phi_1420_ = select(_e261_, _e260_, (_e260_ < _e261_));
                            }
                            let _e265_ = phi_1420_;
                            if (_e265_ < _e78_) {
                            } else {
                                phi_2002_ = true;
                                break;
                            }
                            let _e269_ = ozaki_buckets.member[_e265_];
                            let _e270_ = (_e229_ + 4u);
                            if _e230_ {
                                phi_1439_ = 0u;
                            } else {
                                let _e271_ = (_e78_ - 1u);
                                phi_1439_ = select(_e271_, _e270_, (_e270_ < _e271_));
                            }
                            let _e275_ = phi_1439_;
                            if (_e275_ < _e78_) {
                            } else {
                                phi_2002_ = true;
                                break;
                            }
                            let _e279_ = ozaki_buckets.member[_e275_];
                            let _e280_ = bitcast<u32>(_e239_);
                            let _e293_ = (_e224_.member + (_e280_ << bitcast<u32>(16u)));
                            let _e298_ = bitcast<u32>(_e249_);
                            let _e309_ = (_e293_ + (_e298_ << bitcast<u32>(8u)));
                            let _e318_ = (_e309_ + bitcast<u32>(_e259_));
                            let _e324_ = bitcast<u32>(_e269_);
                            let _e337_ = (_e222_.member + (_e324_ << bitcast<u32>(8u)));
                            let _e346_ = (_e337_ + bitcast<u32>(_e279_));
                            phi_1578_ = type_12_(_e346_, ((((_e222_.member_1_ + ((bitcast<u32>((_e269_ >> bitcast<u32>(31i))) << bitcast<u32>(8u)) | (_e324_ >> bitcast<u32>(24u)))) + select(0u, 1u, (_e337_ < _e222_.member))) + bitcast<u32>((_e279_ >> bitcast<u32>(31i)))) + select(0u, 1u, (_e346_ < _e337_))));
                            phi_1579_ = type_12_(_e318_, ((((((_e224_.member_1_ + ((bitcast<u32>((_e239_ >> bitcast<u32>(31i))) << bitcast<u32>(16u)) | (_e280_ >> bitcast<u32>(16u)))) + select(0u, 1u, (_e293_ < _e224_.member))) + ((bitcast<u32>((_e249_ >> bitcast<u32>(31i))) << bitcast<u32>(8u)) | (_e298_ >> bitcast<u32>(24u)))) + select(0u, 1u, (_e309_ < _e293_))) + bitcast<u32>((_e259_ >> bitcast<u32>(31i)))) + select(0u, 1u, (_e318_ < _e309_))));
                        } else {
                            phi_1578_ = _e222_;
                            phi_1579_ = _e224_;
                        }
                        let _e353_ = phi_1578_;
                        let _e355_ = phi_1579_;
                        phi_1334_ = (_e220_ + 256u);
                        phi_1337_ = _e353_;
                        phi_1339_ = _e355_;
                    } else {
                        phi_1334_ = u32();
                        phi_1337_ = type_12_();
                        phi_1339_ = type_12_();
                    }
                    let _e358_ = phi_1334_;
                    let _e360_ = phi_1337_;
                    let _e362_ = phi_1339_;
                    phi_1333_ = _e358_;
                    phi_1336_ = _e360_;
                    phi_1338_ = _e362_;
                    phi_2002_ = false;
                    if !(_e225_) {
                        break;
                    }
                }
                let _e365_ = phi_2002_;
                if _e365_ {
                    break;
                }
                let _e367_ = local_8_;
                let _e370_ = local_9_;
                let _e373_ = local_10_;
                let _e376_ = local_11_;
                let _e378_ = (_e79_ & 255u);
                let _e379_ = (_e378_ < 1024u);
                if _e379_ {
                } else {
                    break;
                }
                reduce_i32_[_e378_] = bitcast<i32>(_e367_.member);
                let _e382_ = (256u + _e378_);
                let _e383_ = (_e382_ < 1024u);
                if _e383_ {
                } else {
                    break;
                }
                reduce_i32_[_e382_] = bitcast<i32>(_e370_.member_1_);
                let _e386_ = (512u + _e378_);
                let _e387_ = (_e386_ < 1024u);
                if _e387_ {
                } else {
                    break;
                }
                reduce_i32_[_e386_] = bitcast<i32>(_e373_.member);
                let _e390_ = (768u + _e378_);
                let _e391_ = (_e390_ < 1024u);
                if _e391_ {
                } else {
                    break;
                }
                reduce_i32_[_e390_] = bitcast<i32>(_e376_.member_1_);
                workgroupBarrier();
                phi_1618_ = 128u;
                loop {
                    let _e395_ = phi_1618_;
                    let _e396_ = (_e395_ > 0u);
                    if _e396_ {
                        if (_e378_ < _e395_) {
                            let _e398_ = (_e378_ + _e395_);
                            if _e379_ {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            let _e399_ = reduce_i32_[_e378_];
                            let _e400_ = bitcast<u32>(_e399_);
                            if _e383_ {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            let _e401_ = reduce_i32_[_e382_];
                            if (_e398_ < 1024u) {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            let _e405_ = reduce_i32_[_e398_];
                            let _e407_ = (256u + _e398_);
                            if (_e407_ < 1024u) {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            let _e410_ = reduce_i32_[_e407_];
                            let _e412_ = (_e400_ + bitcast<u32>(_e405_));
                            if _e379_ {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            reduce_i32_[_e378_] = bitcast<i32>(_e412_);
                            if _e383_ {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            reduce_i32_[_e382_] = bitcast<i32>(((bitcast<u32>(_e401_) + bitcast<u32>(_e410_)) + select(0u, 1u, (_e412_ < _e400_))));
                            if _e387_ {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            let _e419_ = reduce_i32_[_e386_];
                            let _e420_ = bitcast<u32>(_e419_);
                            if _e391_ {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            let _e421_ = reduce_i32_[_e390_];
                            let _e423_ = (512u + _e398_);
                            if (_e423_ < 1024u) {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            let _e426_ = reduce_i32_[_e423_];
                            let _e428_ = (768u + _e398_);
                            if (_e428_ < 1024u) {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            let _e431_ = reduce_i32_[_e428_];
                            let _e433_ = (_e420_ + bitcast<u32>(_e426_));
                            if _e387_ {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            reduce_i32_[_e386_] = bitcast<i32>(_e433_);
                            if _e391_ {
                            } else {
                                phi_2036_ = true;
                                break;
                            }
                            reduce_i32_[_e390_] = bitcast<i32>(((bitcast<u32>(_e421_) + bitcast<u32>(_e431_)) + select(0u, 1u, (_e433_ < _e420_))));
                        }
                        workgroupBarrier();
                        phi_1619_ = (_e395_ >> bitcast<u32>(1i));
                    } else {
                        phi_1619_ = u32();
                    }
                    let _e443_ = phi_1619_;
                    phi_1618_ = _e443_;
                    phi_2036_ = _e365_;
                    if !(_e396_) {
                        break;
                    }
                }
                let _e446_ = phi_2036_;
                if _e446_ {
                    break;
                }
                let _e448_ = reduce_i32_[0];
                let _e449_ = bitcast<u32>(_e448_);
                let _e451_ = reduce_i32_[256];
                let _e452_ = bitcast<u32>(_e451_);
                let _e454_ = reduce_i32_[512];
                let _e455_ = bitcast<u32>(_e454_);
                let _e457_ = reduce_i32_[768];
                let _e458_ = bitcast<u32>(_e457_);
                workgroupBarrier();
                if (_e79_ == 0u) {
                    if _e213_.member_4_ {
                        let _e462_ = (_e88_ * 4u);
                        let _e465_ = uniforms.member.member_7_;
                        if ((_e465_ & 1u) == 0u) {
                            phi_1872_ = type_12_(_e455_, _e458_);
                            phi_1873_ = type_12_(_e449_, _e452_);
                        } else {
                            let _e468_ = (_e78_ == 0u);
                            if _e468_ {
                                phi_1791_ = 0u;
                            } else {
                                let _e469_ = (_e78_ - 1u);
                                phi_1791_ = select(_e469_, _e462_, (_e462_ < _e469_));
                            }
                            let _e473_ = phi_1791_;
                            if (_e473_ < _e78_) {
                            } else {
                                break;
                            }
                            let _e477_ = ozaki_buckets.member[_e473_];
                            let _e479_ = (_e462_ + 1u);
                            if _e468_ {
                                phi_1811_ = 0u;
                            } else {
                                let _e480_ = (_e78_ - 1u);
                                phi_1811_ = select(_e480_, _e479_, (_e479_ < _e480_));
                            }
                            let _e484_ = phi_1811_;
                            if (_e484_ < _e78_) {
                            } else {
                                break;
                            }
                            let _e488_ = ozaki_buckets.member[_e484_];
                            let _e490_ = (_e462_ + 2u);
                            if _e468_ {
                                phi_1831_ = 0u;
                            } else {
                                let _e491_ = (_e78_ - 1u);
                                phi_1831_ = select(_e491_, _e490_, (_e490_ < _e491_));
                            }
                            let _e495_ = phi_1831_;
                            if (_e495_ < _e78_) {
                            } else {
                                break;
                            }
                            let _e499_ = ozaki_buckets.member[_e495_];
                            let _e501_ = (_e462_ + 3u);
                            if _e468_ {
                                phi_1851_ = 0u;
                            } else {
                                let _e502_ = (_e78_ - 1u);
                                phi_1851_ = select(_e502_, _e501_, (_e501_ < _e502_));
                            }
                            let _e506_ = phi_1851_;
                            if (_e506_ < _e78_) {
                            } else {
                                break;
                            }
                            let _e510_ = ozaki_buckets.member[_e506_];
                            let _e512_ = (_e449_ + bitcast<u32>(_e477_));
                            let _e518_ = (_e455_ + bitcast<u32>(_e499_));
                            phi_1872_ = type_12_(_e518_, ((_e458_ + bitcast<u32>(_e510_)) + select(0u, 1u, (_e518_ < _e455_))));
                            phi_1873_ = type_12_(_e512_, ((_e452_ + bitcast<u32>(_e488_)) + select(0u, 1u, (_e512_ < _e449_))));
                        }
                        let _e525_ = phi_1872_;
                        let _e527_ = phi_1873_;
                        let _e529_ = (_e78_ == 0u);
                        if _e529_ {
                            phi_1885_ = 0u;
                        } else {
                            let _e530_ = (_e78_ - 1u);
                            phi_1885_ = select(_e530_, _e462_, (_e462_ < _e530_));
                        }
                        let _e534_ = phi_1885_;
                        if (_e534_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e534_] = bitcast<i32>(_e527_.member);
                        let _e540_ = (_e462_ + 1u);
                        if _e529_ {
                            phi_1905_ = 0u;
                        } else {
                            let _e541_ = (_e78_ - 1u);
                            phi_1905_ = select(_e541_, _e540_, (_e540_ < _e541_));
                        }
                        let _e545_ = phi_1905_;
                        if (_e545_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e545_] = bitcast<i32>(_e527_.member_1_);
                        let _e551_ = (_e462_ + 2u);
                        if _e529_ {
                            phi_1925_ = 0u;
                        } else {
                            let _e552_ = (_e78_ - 1u);
                            phi_1925_ = select(_e552_, _e551_, (_e551_ < _e552_));
                        }
                        let _e556_ = phi_1925_;
                        if (_e556_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e556_] = bitcast<i32>(_e525_.member);
                        let _e562_ = (_e462_ + 3u);
                        if _e529_ {
                            phi_1945_ = 0u;
                        } else {
                            let _e563_ = (_e78_ - 1u);
                            phi_1945_ = select(_e563_, _e562_, (_e562_ < _e563_));
                        }
                        let _e567_ = phi_1945_;
                        if (_e567_ < _e78_) {
                        } else {
                            break;
                        }
                        ozaki_buckets.member[_e567_] = bitcast<i32>(_e525_.member_1_);
                    }
                }
            }
            break;
        }
    }
    return;
}

@compute @workgroup_size(256, 1, 1) 
fn ozaki_gram_rhs_i32(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    wg_id_1_ = wg_id;
    lid_1_ = lid;
    function_();
    return;
}
